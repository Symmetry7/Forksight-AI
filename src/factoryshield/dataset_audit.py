"""Audit every local source image/annotation without training or certifying unknown provenance."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import hashlib
import html
import json
import math
from pathlib import Path
import platform
import random
import shutil
import stat
import zipfile

import cv2
import numpy as np
from PIL import ExifTags, Image
import psutil

from factoryshield.artifacts import file_sha256
from factoryshield.dataset import IMAGE_EXTENSIONS, image_fingerprints, read_config


def extract_verified(config: dict) -> dict:
    """Check archive identity, CRC, disk budget, and member paths before local extraction."""
    path = config["archive"]
    digest = file_sha256(path)
    if digest != config["archive_sha256"]:
        raise ValueError("Archive checksum does not match the selected release.")
    destination = config["root"].parent.resolve()
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        needed = sum(entry.file_size for entry in entries)
        if shutil.disk_usage(destination).free < needed + 1024 ** 3:
            raise OSError("Not enough disk space to extract with 1 GiB safety headroom.")
        targets = set()
        for entry in entries:
            target = (destination / entry.filename).resolve()
            if (not target.is_relative_to(config["root"])
                    or stat.S_ISLNK(entry.external_attr >> 16) or target in targets):
                raise ValueError(f"Unsafe or unexpected archive member: {entry.filename}")
            targets.add(target)
            if not entry.is_dir() and target.exists():
                raise FileExistsError(f"Refusing to overwrite an extracted file: {target}")
        corrupt = archive.testzip()
        if corrupt is not None:
            raise ValueError(f"Archive CRC error: {corrupt}")
        archive.extractall(destination)
    return {"sha256": digest, "compressed_bytes": path.stat().st_size,
            "uncompressed_bytes": needed, "members": len(entries), "crc_errors": 0}


def verify_extracted_archive(config: dict) -> dict:
    """Compare every extracted file, including labels and notices, with the pinned ZIP bytes."""
    mismatches = []
    checked = 0
    with zipfile.ZipFile(config["archive"]) as archive:
        crc_error = archive.testzip()
        for entry in archive.infolist():
            if entry.is_dir():
                continue
            path = (config["root"].parent / entry.filename).resolve()
            if not path.is_relative_to(config["root"]):
                raise ValueError(f"Unsafe archive member: {entry.filename}")
            checked += 1
            if not path.is_file():
                mismatches.append({"file": entry.filename, "reason": "missing extracted file"})
                continue
            with archive.open(entry) as source:
                digest = hashlib.file_digest(source, "sha256").hexdigest()
            if digest != file_sha256(path):
                mismatches.append({"file": entry.filename, "reason": "extracted bytes changed"})
    return {"checked_files": checked, "crc_error": crc_error, "mismatches": mismatches,
            "compressed_bytes": config["archive"].stat().st_size}


def parse_annotations(path: Path, names: list[str], width: int, height: int) -> dict:
    """Count all named rows, validate geometry, and flag duplicate/tiny target boxes."""
    report = {"missing": not path.is_file(), "empty": False, "rows": 0,
              "class_counts": Counter(), "valid_class_counts": Counter(),
              "boxes": [], "preview_boxes": [], "errors": [], "duplicate_rows": 0,
              "tiny_target_boxes": 0, "small_target_boxes": 0, "overlap_candidates": []}
    if report["missing"]:
        return report
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as error:
        report["errors"].append({"line": 0, "reason": str(error), "text": ""})
        return report
    seen = set()
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        report["rows"] += 1
        try:
            values = tuple(map(float, line.split()))
            if len(values) != 5 or not all(math.isfinite(value) for value in values):
                raise ValueError("expected five finite values")
            class_id, center_x, center_y, box_width, box_height = values
            if not class_id.is_integer() or not 0 <= class_id < len(names):
                raise ValueError("invalid class ID")
            name = names[int(class_id)].casefold()
            report["class_counts"][name] += 1
            box = {"class": name, "class_id": int(class_id), "line": line_number,
                   "xyxy": [(center_x - box_width / 2) * width,
                            (center_y - box_height / 2) * height,
                            (center_x + box_width / 2) * width,
                            (center_y + box_height / 2) * height]}
            if box_width > 0 and box_height > 0:
                report["preview_boxes"].append(box)
            if (not 0 <= center_x <= 1 or not 0 <= center_y <= 1
                    or not 0 < box_width <= 1 or not 0 < box_height <= 1
                    or center_x - box_width / 2 < -1e-6 or center_y - box_height / 2 < -1e-6
                    or center_x + box_width / 2 > 1 + 1e-6
                    or center_y + box_height / 2 > 1 + 1e-6):
                excursion = max(0, box_width / 2 - center_x, box_height / 2 - center_y,
                                center_x + box_width / 2 - 1, center_y + box_height / 2 - 1)
                box["bounds_flag"] = True
                report["errors"].append({"line": line_number,
                                        "reason": "out-of-range or nonpositive box geometry",
                                        "text": line, "edge_excursion_normalized": excursion})
                continue
            if values in seen:
                report["duplicate_rows"] += 1
            seen.add(values)
            report["valid_class_counts"][name] += 1
            report["boxes"].append(box)
            if name in {"person", "forklift"}:
                report["tiny_target_boxes"] += min(box_width * width, box_height * height) < 4
                report["small_target_boxes"] += box_width * width * box_height * height < 32 ** 2
        except ValueError as error:
            report["errors"].append({"line": line_number, "reason": str(error), "text": line})
    report["empty"] = report["rows"] == 0
    targets = [box for box in report["boxes"] if box["class"] in {"person", "forklift"}]
    for index, box in enumerate(targets):
        for other in targets[:index]:
            if box["class"] != other["class"]:
                continue
            left, top, right, bottom = box["xyxy"]
            other_left, other_top, other_right, other_bottom = other["xyxy"]
            intersection = max(0, min(right, other_right) - max(left, other_left)) * max(
                0, min(bottom, other_bottom) - max(top, other_top))
            union = ((right - left) * (bottom - top)
                     + (other_right - other_left) * (other_bottom - other_top) - intersection)
            if union and intersection / union >= 0.95:
                report["overlap_candidates"].append([other["line"], box["line"]])
    return report


def inspect_image_metadata(path: Path) -> dict:
    """Verify Pillow decoding and collect provenance-relevant tags without inferring origin."""
    with Image.open(path) as source:
        source.load()
        exif = source.getexif()
        tags = {ExifTags.TAGS.get(key, str(key)): str(value)[:1000]
                for key, value in exif.items() if ExifTags.TAGS.get(key) in
                {"Software", "Make", "Model", "Artist", "Copyright", "ImageDescription", "DateTime"}}
        textual = {key: str(value)[:2000] for key, value in source.info.items()
                   if key.lower() in {"description", "comment", "software", "author", "source", "parameters", "prompt"}}
        return {"exif_tags": tags, "text_tags": textual,
                "metadata_keys": sorted(source.info), "format": source.format}


def duplicate_groups(records: list[dict], key: str) -> list[list[str]]:
    """Return exact hash groups while preserving every original source file."""
    groups = defaultdict(list)
    for record in records:
        if record.get(key) is not None:
            groups[record[key]].append(record["image"])
    return [paths for paths in groups.values() if len(paths) > 1]


def hardware_snapshot(windows_path: Path | None = None) -> dict:
    """Capture current RAM/disk, Windows GPU evidence, and the installed CUDA capability."""
    import torch

    memory = psutil.virtual_memory()
    disk = shutil.disk_usage(Path.cwd())
    windows = (json.loads(windows_path.read_text(encoding="utf-8-sig"))
               if windows_path is not None and windows_path.is_file() else None)
    return {"captured_utc": datetime.now(timezone.utc).isoformat(), "platform": platform.platform(),
            "processor": platform.processor(), "physical_cores": psutil.cpu_count(logical=False),
            "logical_cpus": psutil.cpu_count(), "ram_total_bytes": memory.total,
            "ram_available_bytes": memory.available, "workspace_disk_total_bytes": disk.total,
            "workspace_disk_free_bytes": disk.free, "torch_version": torch.__version__,
            "torch_cuda_available": torch.cuda.is_available(), "torch_cuda_runtime": torch.version.cuda,
            "cuda_devices": [{"name": torch.cuda.get_device_name(index),
                              "total_vram_bytes": torch.cuda.get_device_properties(index).total_memory}
                             for index in range(torch.cuda.device_count())],
            "windows": windows,
            "vram_note": "Win32 AdapterRAM is reported adapter memory; integrated shared-memory limit/free VRAM is not established by that field."}


def render_annotated(root: Path, record: dict, maximum: int = 1280) -> np.ndarray:
    """Draw only ground-truth person/forklift boxes and explicitly label origin unknown."""
    frame = cv2.imread(str(root / record["image"]))
    if frame is None:
        raise ValueError(f"Cannot preview corrupt image: {record['image']}")
    height, width = frame.shape[:2]
    scale = min(1.0, maximum / max(height, width))
    frame = cv2.resize(frame, (round(width * scale), round(height * scale)))
    for box in record["annotation"].get("preview_boxes", record["annotation"]["boxes"]):
        if box["class"] not in {"person", "forklift"}:
            continue
        left, top, right, bottom = [round(value * scale) for value in box["xyxy"]]
        color = (30, 230, 30) if box["class"] == "person" else (0, 165, 255)
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        position = (max(0, left), max(14, top - 4))
        label = box["class"] + (" [bounds]" if box.get("bounds_flag") else "")
        cv2.putText(frame, label, position, cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, label, position, cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    color, 1, cv2.LINE_AA)
    banner = np.full((58, frame.shape[1], 3), 245, dtype=np.uint8)
    text = f"#{record['index']:04d} | {record['split']} | origin UNKNOWN | GT boxes"
    cv2.putText(banner, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (20, 20, 20), 1, cv2.LINE_AA)
    counts = record["annotation"]["class_counts"]
    cv2.putText(banner, f"person={counts.get('person', 0)} forklift={counts.get('forklift', 0)}",
                (8, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (20, 20, 20), 1, cv2.LINE_AA)
    return np.concatenate([banner, frame], axis=0)


def contact_sheet(root: Path, records: list[dict], path: Path, columns: int = 4) -> None:
    """Render a deterministic grid of annotated images for visual inspection."""
    cell_width, cell_height = 480, 400
    rows = math.ceil(len(records) / columns)
    canvas = np.full((max(1, rows) * cell_height, columns * cell_width, 3), 230, dtype=np.uint8)
    for index, record in enumerate(records):
        annotated = render_annotated(root, record)
        scale = min(cell_width / annotated.shape[1], cell_height / annotated.shape[0])
        image = cv2.resize(annotated, (round(annotated.shape[1] * scale), round(annotated.shape[0] * scale)))
        left = (index % columns) * cell_width
        top = (index // columns) * cell_height
        canvas[top:top + image.shape[0], left:left + image.shape[1]] = image
    if not cv2.imwrite(str(path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92]):
        raise OSError(f"Could not write preview: {path}")


def create_previews(root: Path, records: list[dict], output: Path, seed: int) -> dict:
    """Save random and stratified samples, plus all-image annotated overview sheets."""
    output.mkdir(parents=True, exist_ok=True)
    valid = [record for record in records if record["decode_ok"]]
    generator = random.Random(seed)
    selected = generator.sample(valid, min(16, len(valid)))
    contact_sheet(root, selected, output / "random_preview.jpg")
    cohorts = {"person_only": [], "forklift_only": [], "both": [], "neither": []}
    for record in valid:
        counts = record["annotation"]["class_counts"]
        person, forklift = counts.get("person", 0) > 0, counts.get("forklift", 0) > 0
        key = "both" if person and forklift else "person_only" if person else "forklift_only" if forklift else "neither"
        cohorts[key].append(record)
    stratified = []
    for cohort in cohorts.values():
        stratified.extend(generator.sample(cohort, min(8, len(cohort))))
    if stratified:
        contact_sheet(root, stratified, output / "stratified_preview.jpg")
    individual = {record["image"]: record for record in selected + stratified}
    for record in individual.values():
        cv2.imwrite(str(output / f"image_{record['index']:04d}.jpg"), render_annotated(root, record))
    for offset in range(0, len(valid), 20):
        contact_sheet(root, valid[offset:offset + 20], output / f"overview_{offset // 20 + 1:02d}.jpg")
    items = "\n".join(f'<figure><a href="image_{record["index"]:04d}.jpg"><img loading="lazy" '
                      f'src="image_{record["index"]:04d}.jpg" width="480"></a><figcaption>'
                      f'{html.escape(record["image"])} | origin unknown</figcaption></figure>'
                      for record in individual.values())
    page = ('<!doctype html><meta charset="utf-8"><title>ForkSight AI annotation preview</title>'
            '<h1>Construction-PPE: annotated samples</h1><p>Seed ' + str(seed)
            + '. Publisher annotation boxes: green person, orange forklift. [bounds] marks a strict '
            'geometry flag; drawing clips at image edges, without changing source labels. '
            'No model predictions. Image origin is unverified. Images/annotations: Ultralytics, '
            '<a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. '
            'Changes: target-only boxes, banners, resizing and contact sheets.</p>' + items)
    (output / "index.html").write_text(page, encoding="utf-8")
    selection = {"seed": seed, "random_indices": [record["index"] for record in selected],
                 "stratified_indices": [record["index"] for record in stratified],
                 "cohort_image_counts": {key: len(value) for key, value in cohorts.items()}}
    (output / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    return selection


def audit_dataset(config: dict, output: Path, windows_path: Path | None = None) -> dict:
    """Inspect every file and annotation, preserving all defects and unknown provenance in reports."""
    output.mkdir(parents=True, exist_ok=True)
    if file_sha256(config["archive"]) != config["archive_sha256"]:
        raise ValueError("Source archive identity changed.")
    archive_integrity = verify_extracted_archive(config)
    root = config["root"]
    manifest_path = root / "manifest.jsonl"
    publisher_rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    publisher = {(row["split"], row["file"]): row for row in publisher_rows}
    records = []
    manifest_errors = []
    corrupt = []
    for split in ("train", "val", "test"):
        image_directory = root / "images" / split
        for path in sorted(image_directory.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            frame = cv2.imread(str(path))
            record = {"index": len(records) + 1, "image": path.relative_to(root).as_posix(),
                      "split": split, "sha256": file_sha256(path), "decode_ok": frame is not None,
                      "provenance": "unknown", "pixels_sha256": None, "phash": None}
            width, height = (frame.shape[1], frame.shape[0]) if frame is not None else (0, 0)
            record.update({"width": width, "height": height})
            try:
                record["metadata"] = inspect_image_metadata(path)
                if frame is None:
                    raise ValueError("OpenCV could not decode image")
                record["pixels_sha256"], record["phash"] = image_fingerprints(path)
            except (OSError, ValueError) as error:
                corrupt.append({"image": record["image"], "reason": str(error)})
                record["decode_ok"] = False
            label = root / "labels" / split / path.relative_to(image_directory).with_suffix(".txt")
            record["annotation"] = parse_annotations(label, config["source_names"], width, height)
            source = publisher.get((split, path.name))
            if source is None:
                manifest_errors.append({"image": record["image"], "reason": "missing publisher entry"})
            else:
                comparisons = {"sha256": record["sha256"], "annotations": record["annotation"]["rows"],
                               "width": width, "height": height}
                for key, value in comparisons.items():
                    if key in source and source[key] != value:
                        manifest_errors.append({"image": record["image"], "field": key,
                                                "expected": source[key], "observed": value})
            records.append(record)
            if len(records) % 100 == 0:
                print(f"Audited {len(records)} images", flush=True)
    names = [name.casefold() for name in config["source_names"]]
    splits = {}
    all_classes = Counter()
    for split in ("train", "val", "test"):
        subset = [record for record in records if record["split"] == split]
        counts = Counter()
        image_counts = Counter()
        both = 0
        neither = 0
        for record in subset:
            counts.update(record["annotation"]["class_counts"])
            image_counts.update(record["annotation"]["class_counts"].keys())
            has_person = record["annotation"]["class_counts"].get("person", 0) > 0
            has_forklift = record["annotation"]["class_counts"].get("forklift", 0) > 0
            both += has_person and has_forklift
            neither += not has_person and not has_forklift
        splits[split] = {"images": len(subset), "images_with_person": image_counts["person"],
                         "images_with_forklift": image_counts["forklift"], "images_with_both": both,
                         "images_with_neither_target": neither, "instances": dict(counts),
                         "class_image_counts": dict(image_counts),
                         "verified_real_images": 0, "verified_generated_images": 0,
                         "unknown_origin_images": len(subset)}
        all_classes.update(counts)
    valid = [record for record in records if record["decode_ok"]]
    pairs = []
    for index, record in enumerate(valid):
        for other in valid[:index]:
            distance = (record["phash"] ^ other["phash"]).bit_count()
            if distance <= config["perceptual_distance"]:
                pairs.append({"left": other["image"], "right": record["image"], "distance": distance,
                              "cross_split": record["split"] != other["split"]})
    pairs.sort(key=lambda pair: (pair["distance"], pair["left"], pair["right"]))
    annotation_errors = [{"image": record["image"], **error} for record in records
                         for error in record["annotation"]["errors"]]
    labels = {path.relative_to(root).as_posix() for path in (root / "labels").rglob("*.txt")}
    expected_labels = {"labels/" + str(Path(record["image"]).relative_to("images").with_suffix(".txt")).replace("\\", "/")
                       for record in records}
    known_keys = {(record["split"], Path(record["image"]).name) for record in records}
    report = {
        "schema_version": 1, "audited_utc": datetime.now(timezone.utc).isoformat(),
        "training_started": False, "source_root": str(root),
        "archive_sha256": config["archive_sha256"], "images": len(records), "splits": splits,
        "archive_integrity": archive_integrity,
        "expected_images": config["expected_images"],
        "expected_image_count_matches": len(records) == config["expected_images"],
        "orphan_labels": sorted(labels - expected_labels),
        "images_with_person": sum(split["images_with_person"] for split in splits.values()),
        "images_with_forklift": sum(split["images_with_forklift"] for split in splits.values()),
        "images_with_both": sum(split["images_with_both"] for split in splits.values()),
        "class_instances": {name: all_classes[name] for name in names},
        "annotation_rows": sum(record["annotation"]["rows"] for record in records),
        "annotation_errors": annotation_errors,
        "valid_class_instances": dict(sum((Counter(record["annotation"]["valid_class_counts"])
                                          for record in records), Counter())),
        "missing_labels": [record["image"] for record in records if record["annotation"]["missing"]],
        "empty_labels": [record["image"] for record in records if record["annotation"]["empty"]],
        "duplicate_annotation_rows": sum(record["annotation"]["duplicate_rows"] for record in records),
        "high_overlap_target_pairs": [{"image": record["image"], "lines": pair} for record in records
                                      for pair in record["annotation"]["overlap_candidates"]],
        "tiny_target_boxes_min_side_below_4px": sum(record["annotation"]["tiny_target_boxes"] for record in records),
        "small_target_boxes_area_below_32_squared": sum(record["annotation"]["small_target_boxes"] for record in records),
        "corrupted_images": corrupt, "file_duplicate_groups": duplicate_groups(records, "sha256"),
        "pixel_duplicate_groups": duplicate_groups(records, "pixels_sha256"),
        "near_duplicate_candidates": pairs,
        "cross_split_near_duplicate_candidates": sum(pair["cross_split"] for pair in pairs),
        "publisher_manifest_errors": manifest_errors,
        "publisher_manifest_entries": len(publisher_rows),
        "publisher_manifest_duplicate_keys": len(publisher_rows) - len(publisher),
        "publisher_manifest_unmatched_entries": [list(key) for key in publisher if key not in known_keys],
        "publisher_manifest_fields": dict(Counter(key for row in publisher_rows for key in row)),
        "publisher_manifest_dimensions_missing": sum("width" not in row or "height" not in row for row in publisher_rows),
        "provenance": {"verified_real": 0, "verified_generated": 0, "unknown": len(records),
                       "evidence": "README describes a mixed corpus. Publisher manifest has no origin/source/scene identifiers. EXIF/editor tags do not verify capture provenance."},
        "image_dimensions": {"width_min": min((record["width"] for record in valid), default=None),
                             "width_max": max((record["width"] for record in valid), default=None),
                             "height_min": min((record["height"] for record in valid), default=None),
                             "height_max": max((record["height"] for record in valid), default=None)},
        "hardware": hardware_snapshot(windows_path),
        "prepared_dataset_created": False,
        "holdout_status": "Publisher train/val only; no real-only or scene-independent holdout can be certified. New split is blocked on provenance review.",
    }
    report["previews"] = create_previews(root, records, output / "previews", 42)
    (output / "audit.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    (output / "image_records.json").write_text(json.dumps(records, indent=2, allow_nan=False), encoding="utf-8")
    with (output / "image_counts.csv").open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=["index", "image", "split", "person", "forklift", "origin", "width", "height", "decode_ok", "annotation_errors"])
        writer.writeheader()
        for record in records:
            counts = record["annotation"]["class_counts"]
            writer.writerow({"index": record["index"], "image": record["image"], "split": record["split"],
                             "person": counts.get("person", 0), "forklift": counts.get("forklift", 0),
                             "origin": "unknown", "width": record["width"], "height": record["height"],
                             "decode_ok": record["decode_ok"], "annotation_errors": len(record["annotation"]["errors"])})
    review_path = output / "provenance_review.csv"
    if not review_path.exists():
        with review_path.open("x", newline="", encoding="utf-8") as target:
            writer = csv.DictWriter(target, fieldnames=["image", "group_id", "origin", "reviewed"])
            writer.writeheader()
            writer.writerows({"image": record["image"], "group_id": "", "origin": "unknown", "reviewed": "false"} for record in records)
    return report


def main(argv: list[str] | None = None) -> int:
    """Optionally extract a verified local archive, audit all files, and generate previews."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/dataset_preparation.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs/dataset_audit"))
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--windows-hardware", type=Path, default=Path("outputs/dataset_audit/hardware_windows.json"))
    args = parser.parse_args(argv)
    config = read_config(args.config)
    if args.extract:
        extraction = extract_verified(config)
        print(json.dumps({"extraction": extraction}), flush=True)
    report = audit_dataset(config, args.output, args.windows_hardware)
    print(json.dumps({key: report[key] for key in ("images", "images_with_person", "images_with_forklift", "images_with_both", "class_instances", "provenance")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
