"""Prepare local YOLO annotations with audited provenance and grouped holdouts."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import shutil
import zipfile

import cv2
import numpy as np

from factoryshield.artifacts import file_sha256


CLASS_NAMES = ["person", "forklift"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def read_config(path: Path) -> dict:
    """Read a source recipe and resolve its local paths relative to the recipe file."""
    config = json.loads(path.read_text(encoding="utf-8"))
    for key in ("root", "archive", "output"):
        config[key] = (path.parent / config[key]).resolve()
    config["config_sha256"] = file_sha256(path)
    if (not config["source_names"] or len(set(config["source_names"])) != len(config["source_names"])
            or not 0 <= config["perceptual_distance"] <= 64):
        raise ValueError("Invalid source class names or perceptual distance.")
    normalized = [name.casefold() for name in config["source_names"]]
    if any(name not in normalized for name in CLASS_NAMES):
        raise ValueError("Source must explicitly annotate both person and forklift.")
    ratios = config["real_split_ratios"]
    if set(ratios) != {"train", "val", "test"} or any(value <= 0 for value in ratios.values()):
        raise ValueError("Provide positive train/val/test ratios.")
    if not np.isclose(sum(ratios.values()), 1):
        raise ValueError("Split ratios must sum to one.")
    return config


def read_labels(path: Path, names: list[str]) -> tuple[list[tuple], Counter]:
    """Validate every source box, retain only target classes, and count source instances."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing annotation (empty negatives need an empty file): {path}")
    labels = set()
    counts = Counter()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        values = line.split()
        if len(values) != 5:
            raise ValueError(f"Expected a detection box with five fields: {path}:{number}")
        class_value, center_x, center_y, width, height = map(float, values)
        if (not np.isfinite([class_value, center_x, center_y, width, height]).all()
                or not class_value.is_integer() or not 0 <= class_value < len(names)
                or not 0 <= center_x <= 1 or not 0 <= center_y <= 1
                or not 0 < width <= 1 or not 0 < height <= 1
                or center_x - width / 2 < -1e-6 or center_y - height / 2 < -1e-6
                or center_x + width / 2 > 1 + 1e-6 or center_y + height / 2 > 1 + 1e-6):
            raise ValueError(f"Invalid class or normalized box: {path}:{number}")
        name = names[int(class_value)].casefold()
        counts[name] += 1
        if name in CLASS_NAMES:
            labels.add((CLASS_NAMES.index(name), center_x, center_y, width, height))
    return sorted(labels), counts


def image_fingerprints(path: Path) -> tuple[str, int]:
    """Hash decoded pixels and compute a 64-bit DCT hash to find similar images."""
    frame = cv2.imread(str(path))
    if frame is None:
        raise ValueError(f"Unreadable image: {path}")
    pixels = hashlib.sha256(str(frame.shape).encode() + frame.tobytes()).hexdigest()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    coefficients = cv2.dct(cv2.resize(gray, (32, 32)).astype(np.float32))[:8, :8].flatten()
    bits = coefficients > np.median(coefficients[1:])
    perceptual = int.from_bytes(np.packbits(bits).tobytes(), "big")
    return pixels, perceptual


def scan_source(config: dict) -> tuple[list[dict], Counter]:
    """Verify the pinned local archive, then inventory all images and source labels."""
    if not config["archive"].is_file():
        raise FileNotFoundError(f"Approved local archive is required: {config['archive']}")
    if file_sha256(config["archive"]) != config["archive_sha256"]:
        raise ValueError("Archive checksum differs from the reviewed release; do not guess class IDs.")
    with zipfile.ZipFile(config["archive"]) as archive:
        members = archive.namelist()
        for category in ("images", "labels"):
            for split in config["source_splits"]:
                directory = config["root"] / category / split
                for path in sorted(directory.rglob("*")):
                    if not path.is_file():
                        continue
                    relative = path.relative_to(config["root"]).as_posix()
                    matches = [name for name in members if name == relative or name.endswith("/" + relative)]
                    if len(matches) != 1:
                        raise ValueError(f"Cannot identify a unique original archive member: {relative}")
                    with archive.open(matches[0]) as original:
                        digest = hashlib.file_digest(original, "sha256").hexdigest()
                    if digest != file_sha256(path):
                        raise ValueError(f"Extracted file differs from the pinned archive: {relative}")
    records = []
    counts = Counter()
    for split in config["source_splits"]:
        image_root = config["root"] / "images" / split
        if not image_root.is_dir():
            raise FileNotFoundError(f"Missing extracted image directory: {image_root}")
        for image in sorted(image_root.rglob("*")):
            if not image.is_file() or image.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            image.resolve().relative_to(config["root"])
            label_path = config["root"] / "labels" / split / image.relative_to(image_root).with_suffix(".txt")
            labels, source_counts = read_labels(label_path, config["source_names"])
            pixels, perceptual = image_fingerprints(image)
            records.append({"source_image": image.relative_to(config["root"]).as_posix(),
                            "source_split": split, "sha256": file_sha256(image),
                            "pixels_sha256": pixels, "phash": perceptual, "labels": labels})
            counts.update(source_counts)
    if len(records) != config["expected_images"]:
        raise ValueError(f"Expected {config['expected_images']} images, found {len(records)}.")
    return records, counts


def near_pairs(records: list[dict], distance: int) -> list[tuple[int, int]]:
    """Find conservative near-duplicate candidates before any split is assigned."""
    return [(left, right) for left in range(len(records)) for right in range(left)
            if (records[left]["phash"] ^ records[right]["phash"]).bit_count() <= distance]


def write_inventory(config: dict, review_path: Path) -> None:
    """Write a human-review CSV template and source-count/duplicate-candidate report."""
    records, counts = scan_source(config)
    if review_path.exists() or review_path.with_suffix(".audit.json").exists():
        raise FileExistsError("Review files already exist; refusing to overwrite human work.")
    review_path.parent.mkdir(parents=True, exist_ok=True)
    with review_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=["image", "group_id", "origin", "reviewed"])
        writer.writeheader()
        for record in records:
            writer.writerow({"image": record["source_image"], "group_id": "",
                             "origin": "unknown", "reviewed": "false"})
    candidates = [[records[left]["source_image"], records[right]["source_image"]]
                  for left, right in near_pairs(records, config["perceptual_distance"])]
    report = {"images": len(records), "source_instances": dict(counts),
              "near_duplicate_candidates": candidates, "archive_sha256": config["archive_sha256"]}
    review_path.with_suffix(".audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def read_review(path: Path, records: list[dict]) -> dict:
    """Require complete reviewed labels, real/synthetic provenance, and source-scene groups."""
    with path.open(newline="", encoding="utf-8-sig") as source:
        rows = list(csv.DictReader(source))
    metadata = {}
    for row in rows:
        image = row["image"]
        if (image in metadata or not row["group_id"].strip()
                or row["origin"] not in {"real", "synthetic"} or row["reviewed"].lower() != "true"):
            raise ValueError(f"Incomplete or duplicate provenance/annotation review: {image}")
        metadata[image] = row
    if set(metadata) != {record["source_image"] for record in records}:
        raise ValueError("Review CSV must cover every source image exactly once.")
    return metadata


class ImageGroups:
    """Merge source-scene and perceptual relationships transitively before splitting."""

    def __init__(self, count: int) -> None:
        """Initially place each image in its own connected component."""
        self.parents = list(range(count))

    def find(self, index: int) -> int:
        """Find an image's component root and shorten future lookup paths."""
        while self.parents[index] != index:
            self.parents[index] = self.parents[self.parents[index]]
            index = self.parents[index]
        return index

    def merge(self, left: int, right: int) -> None:
        """Join two components so related images can never cross split boundaries."""
        self.parents[self.find(left)] = self.find(right)


def group_and_deduplicate(records: list[dict], metadata: dict, distance: int) -> tuple[dict, list]:
    """Drop pixel-exact duplicates, reject conflicting labels, and group near duplicates."""
    groups = ImageGroups(len(records))
    scenes = {}
    pixels = {}
    dropped = []
    keep = []
    for index, record in enumerate(records):
        scene = metadata[record["source_image"]]["group_id"].strip()
        if scene in scenes:
            groups.merge(index, scenes[scene])
        scenes[scene] = index
        pixel_key = record["pixels_sha256"]
        if pixel_key in pixels:
            other = pixels[pixel_key]
            if records[other]["labels"] != record["labels"]:
                raise ValueError("Pixel-identical images have conflicting target labels; review them first.")
            groups.merge(index, other)
            dropped.append(record["source_image"])
        else:
            pixels[pixel_key] = index
            keep.append(index)
    for left, right in near_pairs(records, distance):
        groups.merge(left, right)
    origins = defaultdict(set)
    for index, record in enumerate(records):
        origins[groups.find(index)].add(metadata[record["source_image"]]["origin"])
    components = {}
    for index in keep:
        root = groups.find(index)
        component = components.setdefault(root, {"records": [], "real_only": origins[root] == {"real"}})
        component["records"].append(records[index])
    return components, dropped


def assign_splits(components: dict, ratios: dict, seed: int) -> dict:
    """Greedily balance real scene groups; confine all generated/mixed groups to train."""
    real_groups = [(key, group) for key, group in components.items() if group["real_only"]]
    random.Random(seed).shuffle(real_groups)
    real_groups.sort(key=lambda item: len(item[1]["records"]), reverse=True)
    total = sum(len(group["records"]) for _, group in real_groups)
    sizes = Counter()
    classes = {split: set() for split in ratios}
    assignments = {key: "train" for key, group in components.items() if not group["real_only"]}
    for key, group in real_groups:
        present = {label[0] for record in group["records"] for label in record["labels"]}
        count = len(group["records"])
        scores = {}
        for split, ratio in ratios.items():
            target = total * ratio
            improvement = ((sizes[split] + count - target) ** 2 - (sizes[split] - target) ** 2) / max(target, 1)
            scores[split] = improvement - 10 * total * len(present - classes[split])
        selected = min(scores, key=scores.get)
        assignments[key] = selected
        sizes[selected] += count
        classes[selected].update(present)
    for split in ratios:
        present = {label[0] for key, group in components.items() if assignments[key] == split
                   for record in group["records"] for label in record["labels"]}
        if present != {0, 1}:
            raise ValueError(f"Split {split} lacks a target class; obtain more independent real scenes.")
    return assignments


def prepare_dataset(config: dict, review_path: Path) -> dict:
    """Create a new two-class dataset, manifest, attribution, and explicit distribution audit."""
    output = config["output"]
    if output.exists():
        raise FileExistsError(f"Output already exists; choose a new version: {output}")
    records, source_counts = scan_source(config)
    metadata = read_review(review_path, records)
    components, dropped = group_and_deduplicate(records, metadata, config["perceptual_distance"])
    assignments = assign_splits(components, config["real_split_ratios"], config["seed"])
    manifest = {"schema_version": 1, "names": CLASS_NAMES, "seed": config["seed"],
                "source": config["name"], "source_url": config["source_url"],
                "license": config["license"], "archive_sha256": config["archive_sha256"],
                "config_sha256": config["config_sha256"], "review_sha256": file_sha256(review_path),
                "perceptual_distance": config["perceptual_distance"],
                "source_instances": dict(source_counts), "dropped_exact_duplicates": dropped,
                "split_images": {}, "split_instances": {}, "negative_images": {},
                "origin_images": {"real": 0, "synthetic": 0},
                "origin_instances": {origin: {name: 0 for name in CLASS_NAMES}
                                     for origin in ("real", "synthetic")}, "files": []}
    for split in ("train", "val", "test"):
        (output / "images" / split).mkdir(parents=True)
        (output / "labels" / split).mkdir(parents=True)
        counts = Counter({"person": 0, "forklift": 0})
        image_count = 0
        negative_count = 0
        for key, group in components.items():
            if assignments[key] != split:
                continue
            for record in group["records"]:
                name = record["sha256"] + Path(record["source_image"]).suffix.lower()
                image_path = output / "images" / split / name
                label_path = output / "labels" / split / Path(name).with_suffix(".txt")
                shutil.copyfile(config["root"] / record["source_image"], image_path)
                text = "".join(" ".join([str(label[0])] + [f"{value:.17g}" for value in label[1:]]) + "\n"
                               for label in record["labels"])
                label_path.write_text(text, encoding="utf-8")
                counts.update(CLASS_NAMES[label[0]] for label in record["labels"])
                image_count += 1
                negative_count += not record["labels"]
                origin = metadata[record["source_image"]]["origin"]
                manifest["origin_images"][origin] += 1
                for label in record["labels"]:
                    manifest["origin_instances"][origin][CLASS_NAMES[label[0]]] += 1
                manifest["files"].append({
                    "image": image_path.relative_to(output).as_posix(),
                    "label": label_path.relative_to(output).as_posix(),
                    "image_sha256": file_sha256(image_path), "label_sha256": file_sha256(label_path),
                    "pixels_sha256": record["pixels_sha256"], "phash": record["phash"],
                    "group": key, "split": split, "origin": metadata[record["source_image"]]["origin"],
                    "source_group": metadata[record["source_image"]]["group_id"],
                    "source_image": record["source_image"], "source_split": record["source_split"],
                })
        manifest["split_images"][split] = image_count
        manifest["split_instances"][split] = dict(counts)
        manifest["negative_images"][split] = negative_count
    data = {"path": str(output), "names": CLASS_NAMES,
            "train": "images/train", "val": "images/val", "test": "images/test"}
    (output / "data.yaml").write_text(json.dumps(data, indent=2), encoding="utf-8")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    shutil.copyfile(review_path, output / "review.csv")
    (output / "ATTRIBUTION.txt").write_text(config["attribution"] + "\n" + config["source_url"]
                                           + "\nhttps://creativecommons.org/licenses/by/4.0/\n", encoding="utf-8")
    return manifest


def validate_prepared(data_path: Path) -> dict:
    """Reject changed files, foreign YAML/download hooks, and cross-split grouping/hash leakage."""
    data_path = data_path.resolve()
    root = data_path.parent
    data = json.loads(data_path.read_text(encoding="utf-8"))
    expected = {"path": str(root), "names": CLASS_NAMES,
                "train": "images/train", "val": "images/val", "test": "images/test"}
    if data != expected:
        raise ValueError("Use the generated local-only two-class data.yaml without download hooks.")
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest["names"] != CLASS_NAMES or manifest["schema_version"] != 1:
        raise ValueError("Unexpected prepared dataset schema or classes.")
    if file_sha256(root / "review.csv") != manifest["review_sha256"]:
        raise ValueError("The prepared provenance review changed; rebuild the dataset.")
    groups = {}
    pixels = set()
    images = set()
    labels = set()
    counts = {split: Counter() for split in ("train", "val", "test")}
    for record in manifest["files"]:
        split = record["split"]
        image = (root / record["image"]).resolve()
        label = (root / record["label"]).resolve()
        image.relative_to(root / "images" / split)
        label.relative_to(root / "labels" / split)
        if file_sha256(image) != record["image_sha256"] or file_sha256(label) != record["label_sha256"]:
            raise ValueError("Prepared images/labels changed; rebuild and review the dataset.")
        if (record["group"] in groups and groups[record["group"]] != split
                or record["pixels_sha256"] in pixels
                or split != "train" and record["origin"] != "real"):
            raise ValueError("Duplicate, source-group leakage, or non-real held-out image found.")
        groups[record["group"]] = split
        pixels.add(record["pixels_sha256"])
        images.add(image)
        labels.add(label)
        boxes, _ = read_labels(label, CLASS_NAMES)
        counts[split].update(box[0] for box in boxes)
    for left, record in enumerate(manifest["files"]):
        for other in manifest["files"][:left]:
            if (record["split"] != other["split"]
                    and (record["phash"] ^ other["phash"]).bit_count() <= manifest["perceptual_distance"]):
                raise ValueError("Perceptually similar images cross split boundaries.")
    actual_images = {path.resolve() for path in (root / "images").rglob("*") if path.is_file()}
    actual_labels = {path.resolve() for path in (root / "labels").rglob("*")
                     if path.is_file() and path.suffix != ".cache"}
    if images != actual_images or labels != actual_labels or any(set(count) != {0, 1} for count in counts.values()):
        raise ValueError("Unmanifested files or a split missing a target class were found.")
    return manifest


def main(argv: list[str] | None = None) -> int:
    """Inventory or prepare an already approved local archive; never download data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["inventory", "prepare"])
    parser.add_argument("--config", type=Path, default=Path("configs/dataset_preparation.json"))
    parser.add_argument("--review", type=Path, default=Path("outputs/dataset-review.csv"))
    args = parser.parse_args(argv)
    try:
        config = read_config(args.config)
        if args.action == "inventory":
            write_inventory(config, args.review)
            print(f"Complete annotation/provenance review in {args.review} before preparation.")
        else:
            manifest = prepare_dataset(config, args.review)
            validate_prepared(config["output"] / "data.yaml")
            print(json.dumps({"images": manifest["split_images"], "instances": manifest["split_instances"]}, indent=2))
        return 0
    except (OSError, ValueError, KeyError, zipfile.BadZipFile, cv2.error) as error:
        print(f"Dataset preparation stopped: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
