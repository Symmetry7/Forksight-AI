"""Build a separately labeled preliminary baseline without weakening the strict reviewed-data workflow."""

import argparse
from collections import Counter
from importlib.metadata import distribution
import json
from pathlib import Path
import shutil
import stat
import zipfile

from factoryshield.artifacts import file_sha256
from factoryshield.dataset import CLASS_NAMES, image_fingerprints, read_config, read_labels
from factoryshield.dataset_audit import verify_extracted_archive
from factoryshield.quality_review import clipping_proposal


BASELINE_DATA = {"train": "images/train", "val": "images/val", "names": CLASS_NAMES}
PROFILE = "phase2e_preliminary_baseline"


def write_json(path: Path, value) -> None:
    """Write deterministic, finite JSON artifacts for portable baseline packaging."""
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def build_baseline(config: dict, audit: Path, quality: Path, review: Path, recipe: dict, output: Path) -> dict:
    """Copy source images, apply verified rounding fixes in derivatives, map classes and quarantine unresolved cases."""
    output = output.resolve()
    if output.exists() or output.is_relative_to(config["root"]) or config["root"].is_relative_to(output):
        raise ValueError("Choose a new baseline output outside the raw source.")
    if file_sha256(config["archive"]) != config["archive_sha256"]:
        raise ValueError("Source ZIP identity changed.")
    integrity = verify_extracted_archive(config)
    if integrity["crc_error"] or integrity["mismatches"]:
        raise ValueError("Raw source differs from its archive.")
    ledger = json.loads(review.read_text(encoding="utf-8"))
    if (ledger["source_archive_sha256"] != config["archive_sha256"]
            or ledger["audit_sha256"] != file_sha256(audit / "audit.json")
            or ledger["records_sha256"] != file_sha256(audit / "image_records.json")):
        raise ValueError("Visual-review evidence identity changed.")
    records = json.loads((audit / "image_records.json").read_text(encoding="utf-8"))
    flags = json.loads((quality / "flags.json").read_text(encoding="utf-8"))
    reviewed_ids = {number for first, last in ledger["flag_review"]["reviewed_flag_id_ranges_inclusive"]
                    for number in range(first, last + 1)}
    if (len(records) != config["expected_images"] or len(flags) != recipe["expected_flags"]
            or reviewed_ids != {flag["flag_id"] for flag in flags}):
        raise ValueError("Unexpected source or verified-flag coverage.")
    corrections = {}
    for flag in flags:
        proposal = clipping_proposal(flag["original"])
        if (proposal["numerical_classification"] != "rounding_scale"
                or proposal["proposed"] != flag["proposed"] or proposal["maximum_edge_change"] > 0.00001):
            raise ValueError("Only verified, minimal numerical border corrections are allowed.")
        key = (flag["image"], flag["line"])
        if key in corrections:
            raise ValueError("Duplicate correction instruction.")
        corrections[key] = flag
    needed = sum((config["root"] / record["image"]).stat().st_size for record in records)
    if shutil.disk_usage(output.parent if output.parent.exists() else Path.cwd()).free < needed + 1024 ** 3:
        raise OSError("Not enough disk space for a separate dataset and safety headroom.")
    output.mkdir(parents=True)
    manifest = {"schema_version": 1, "profile": PROFILE, "names": CLASS_NAMES,
                "source_archive_sha256": config["archive_sha256"], "source_review_sha256": file_sha256(review),
                "provenance": "unknown", "evaluation_status": "preliminary_non_independent_validation",
                "independent_test_available": False, "scene_independence_verified": False,
                "split_policy": "publisher train/validation unchanged except explicit quarantines; no test split",
                "perceptual_distance": config["perceptual_distance"], "files": [], "exclusions": [],
                "split_images": {}, "split_instances": {}, "verified_numerical_corrections": [],
                "class_mapping": {"5": 0, "10": 1}, "other_classes": "omitted, not relabeled as targets"}
    transforms = []
    applied = set()
    for record in records:
        source_image = config["root"] / record["image"]
        source_label = (config["root"] / record["image"].replace("images/", "labels/", 1)).with_suffix(".txt")
        if file_sha256(source_image) != record["sha256"]:
            raise ValueError("Source image differs from the reviewed inventory.")
        lines = source_label.read_text(encoding="utf-8").splitlines()
        corrected = []
        for line_number, line in enumerate(lines, 1):
            flag = corrections.get((record["image"], line_number))
            if flag:
                if line != flag["original"] or file_sha256(source_label) != flag["source_label_sha256"]:
                    raise ValueError("Original annotation differs from the verified correction.")
                line = flag["proposed"]
                applied.add(flag["flag_id"])
                manifest["verified_numerical_corrections"].append({
                    "flag_id": flag["flag_id"], "image": record["image"], "line": line_number,
                    "before": flag["original"], "after": line, "source_label_sha256": flag["source_label_sha256"],
                    "reason": "verified export-rounding overshoot; clip image boundary in derivative only",
                    "retained_as_target": int(line.split()[0]) in {5, 10}})
            corrected.append(line)
        corrected_path = output / "corrected_source_labels" / record["split"] / source_label.name
        corrected_path.parent.mkdir(parents=True, exist_ok=True)
        corrected_path.write_text("\n".join(corrected) + "\n", encoding="utf-8")
        read_labels(corrected_path, config["source_names"])
        reason = recipe["exclude_indices"].get(str(record["index"]))
        if reason:
            manifest["exclusions"].append({"index": record["index"], "image": record["image"], "reason": reason})
            continue
        image = output / record["image"]
        label = (output / record["image"].replace("images/", "labels/", 1)).with_suffix(".txt")
        image.parent.mkdir(parents=True, exist_ok=True)
        label.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_image, image)
        mapped = []
        omitted = Counter()
        for line in corrected:
            if not line.strip():
                continue
            fields = line.split()
            class_id = int(fields[0])
            if class_id in {5, 10}:
                mapped.append(" ".join([str({5: 0, 10: 1}[class_id])] + fields[1:]))
            else:
                omitted[config["source_names"][class_id]] += 1
        label.write_text("\n".join(mapped) + ("\n" if mapped else ""), encoding="utf-8")
        _, counts = read_labels(label, CLASS_NAMES)
        transforms.append({"image": record["image"], "source_label_sha256": file_sha256(source_label),
                           "output_label_sha256": file_sha256(label), "mapping": "Person 5->person 0; forklift 10->forklift 1",
                           "omitted_PPE_instances": dict(omitted), "output_instances": dict(counts)})
        manifest["files"].append({"image": record["image"], "label": label.relative_to(output).as_posix(),
                                  "source_index": record["index"], "split": record["split"], "origin": "unknown",
                                  "image_sha256": file_sha256(image), "label_sha256": file_sha256(label),
                                  "pixels_sha256": record["pixels_sha256"], "phash": record["phash"],
                                  "known_related_group": "candidate-orange-gray-assets" if record["index"] in recipe["related_asset_indices"] else None,
                                  "source_scene_identity": "unverified"})
    if applied != reviewed_ids:
        raise ValueError("Not every verified correction was applied exactly once.")
    for split in ("train", "val"):
        subset = [record for record in manifest["files"] if record["split"] == split]
        counts = Counter()
        for record in subset:
            counts.update(read_labels(output / record["label"], CLASS_NAMES)[1])
        manifest["split_images"][split] = len(subset)
        manifest["split_instances"][split] = dict(counts)
    write_json(output / "data.yaml", BASELINE_DATA)
    write_json(output / "changes.json", manifest["verified_numerical_corrections"])
    write_json(output / "class_transforms.json", transforms)
    write_json(output / "exclusions.json", manifest["exclusions"])
    shutil.copyfile(review, output / "source_visual_review.json")
    shutil.copyfile(config["root"] / "LICENSE.txt", output / "LICENSE.txt")
    (output / "ATTRIBUTION.txt").write_text(
        "Ultralytics Construction-PPE, Ultralytics team, November 2026. CC BY 4.0.\n"
        + config["source_url"] + "\nhttps://creativecommons.org/licenses/by/4.0/\n"
        "ForkSight AI changes: verified numerical border clipping in derivative labels; person/forklift mapping; "
        "PPE omission; unresolved-image quarantine. Images unchanged; publisher partitions retained.\n"
        "All image origins UNKNOWN. Validation is preliminary; no independent test or scene separation certified.\n", encoding="utf-8")
    support = [path for path in output.rglob("*") if path.is_file() and "images" not in path.relative_to(output).parts
               and "labels" not in path.relative_to(output).parts]
    manifest["support_sha256"] = {path.relative_to(output).as_posix(): file_sha256(path) for path in sorted(support)}
    write_json(output / "manifest.json", manifest)
    validate_baseline(output)
    return manifest


def validate_baseline(root: Path) -> dict:
    """Validate the explicitly preliminary profile, file identities, two classes and detectable cross-split leakage."""
    root = root.resolve()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("profile") != PROFILE or manifest["schema_version"] != 1
            or manifest["names"] != CLASS_NAMES or manifest["provenance"] != "unknown"
            or manifest["independent_test_available"] is not False
            or manifest["scene_independence_verified"] is not False
            or manifest["evaluation_status"] != "preliminary_non_independent_validation"
            or json.loads((root / "data.yaml").read_text(encoding="utf-8")) != BASELINE_DATA):
        raise ValueError("Only the explicit preliminary, local-only two-class baseline profile is accepted.")
    for relative, digest in manifest["support_sha256"].items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or file_sha256(path) != digest:
            raise ValueError("Supporting audit/annotation evidence changed.")
    expected_images, expected_labels, pixels, known_groups = set(), set(), set(), {}
    counts = {split: Counter() for split in ("train", "val")}
    for record in manifest["files"]:
        split = record["split"]
        if split not in counts or record["origin"] != "unknown":
            raise ValueError("Unexpected split or a falsely asserted image origin.")
        image, label = (root / record["image"]).resolve(), (root / record["label"]).resolve()
        image.relative_to(root / "images" / split)
        label.relative_to(root / "labels" / split)
        if image in expected_images or label in expected_labels:
            raise ValueError("Duplicate manifest entry.")
        if file_sha256(image) != record["image_sha256"] or file_sha256(label) != record["label_sha256"]:
            raise ValueError("Baseline image or annotation changed.")
        pixel_digest, perceptual = image_fingerprints(image)
        if pixel_digest != record["pixels_sha256"] or perceptual != record["phash"] or pixel_digest in pixels:
            raise ValueError("Duplicate image or fingerprint mismatch.")
        group = record["known_related_group"]
        if group and group in known_groups and known_groups[group] != split:
            raise ValueError("A known related-asset candidate crosses partitions.")
        if group:
            known_groups[group] = split
        pixels.add(pixel_digest)
        expected_images.add(image)
        expected_labels.add(label)
        counts[split].update(read_labels(label, CLASS_NAMES)[1])
    for index, record in enumerate(manifest["files"]):
        for other in manifest["files"][:index]:
            if (record["split"] != other["split"]
                    and (record["phash"] ^ other["phash"]).bit_count() <= manifest["perceptual_distance"]):
                raise ValueError("Near-duplicate candidates cross train/validation.")
    actual_images = {path.resolve() for path in (root / "images").rglob("*") if path.is_file()}
    actual_labels = {path.resolve() for path in (root / "labels").rglob("*.txt")}
    if expected_images != actual_images or expected_labels != actual_labels:
        raise ValueError("Unmanifested images or annotations.")
    for split, count in counts.items():
        if (set(count) != set(CLASS_NAMES) or dict(count) != manifest["split_instances"][split]
                or sum(record["split"] == split for record in manifest["files"]) != manifest["split_images"][split]):
            raise ValueError("Split class coverage or counts changed.")
    return manifest


def package_baseline(root: Path, recipe_path: Path, weights: Path, archive: Path) -> dict:
    """Package existing local data, pretrained nano weights, notices and project runtime; never upload."""
    manifest = validate_baseline(root)
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    if recipe["profile"] != PROFILE or file_sha256(weights) != recipe["pretrained_sha256"]:
        raise ValueError("Approved local nano checkpoint or baseline recipe mismatch.")
    if archive.exists() or archive.with_suffix(".manifest.json").exists():
        raise FileExistsError("Package exists; choose a new version.")
    sources = {"dataset/" + path.relative_to(root).as_posix(): path for path in root.rglob("*")
               if path.is_file() and path.suffix != ".cache"}
    sources.update({"runtime/factoryshield/" + path.name: path for path in Path("src/factoryshield").glob("*.py")})
    sources.update({"training_recipe.json": recipe_path, "weights/yolo11n.pt": weights,
                    "requirements.txt": Path("requirements.txt")})
    installed = distribution("ultralytics")
    license_file = next(path for path in installed.files if str(path).endswith("licenses/LICENSE"))
    sources["notices/ultralytics_LICENSE.txt"] = Path(installed.locate_file(license_file))
    for name in ("docs/reference-review.md", "docs/phase2e-colab-guide.md"):
        sources["notices/" + Path(name).name] = Path(name)
    package = {"profile": PROFILE, "dataset_manifest_sha256": file_sha256(root / "manifest.json"),
               "split_images": manifest["split_images"], "split_instances": manifest["split_instances"],
               "training_started": False, "uploaded": False,
               "members": {name: file_sha256(path) for name, path in sorted(sources.items())}}
    archive.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(archive.parent).free < sum(path.stat().st_size for path in sources.values()) + 1024 ** 3:
        raise OSError("Insufficient disk for package plus safety headroom.")
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as target:
        for name, path in sorted(sources.items()):
            member = zipfile.ZipInfo("factoryshield_phase2e/" + name, date_time=(1980, 1, 1, 0, 0, 0))
            member.compress_type = zipfile.ZIP_DEFLATED
            member.external_attr = 0o100644 << 16
            with path.open("rb") as source, target.open(member, "w") as destination:
                shutil.copyfileobj(source, destination)
        member = zipfile.ZipInfo("factoryshield_phase2e/bundle_manifest.json", date_time=(1980, 1, 1, 0, 0, 0))
        member.compress_type = zipfile.ZIP_DEFLATED
        member.external_attr = 0o100644 << 16
        target.writestr(member, json.dumps(package, indent=2))
    package.update({"archive_sha256": file_sha256(archive), "archive_bytes": archive.stat().st_size})
    write_json(archive.with_suffix(".manifest.json"), package)
    archive.with_suffix(".zip.sha256").write_text(package["archive_sha256"] + "\n", encoding="utf-8")
    return package


def unpack_bundle(archive: Path, destination: Path, expected_sha256: str) -> Path:
    """Extract only a hash-approved local bundle to a new path and verify every packaged member."""
    if not expected_sha256 or file_sha256(archive) != expected_sha256:
        raise ValueError("Bundle hash does not match the separately supplied identity.")
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError("Never overwrite an existing cloud extraction.")
    with zipfile.ZipFile(archive) as source:
        targets = set()
        for entry in source.infolist():
            path = (destination / entry.filename).resolve()
            key = str(path).casefold()
            if (not path.is_relative_to(destination / "factoryshield_phase2e") or key in targets
                    or stat.S_ISLNK(entry.external_attr >> 16)):
                raise ValueError("Unsafe or duplicate bundle path.")
            targets.add(key)
        if shutil.disk_usage(destination.parent).free < sum(entry.file_size for entry in source.infolist()) + 1024 ** 3:
            raise OSError("Insufficient extraction space.")
        if source.testzip() is not None:
            raise ValueError("Bundle CRC failure.")
        source.extractall(destination)
    root = destination / "factoryshield_phase2e"
    bundle = json.loads((root / "bundle_manifest.json").read_text(encoding="utf-8"))
    actual = {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}
    if actual != set(bundle["members"]) | {"bundle_manifest.json"}:
        raise ValueError("Unexpected bundle contents.")
    for relative, digest in bundle["members"].items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or file_sha256(path) != digest:
            raise ValueError("Packaged member identity changed.")
    if file_sha256(root / "dataset/manifest.json") != bundle["dataset_manifest_sha256"]:
        raise ValueError("Dataset identity differs from package.")
    validate_baseline(root / "dataset")
    return root


def main(argv: list[str] | None = None) -> int:
    """Build/validate/package a preliminary local baseline without any training or network call."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["build", "validate", "package"])
    parser.add_argument("--output", type=Path, default=Path("data/baseline/factoryshield_yolo11n_v1"))
    parser.add_argument("--recipe", type=Path, default=Path("configs/phase2e_baseline.json"))
    parser.add_argument("--archive", type=Path, default=Path("outputs/colab/factoryshield_phase2e_bundle.zip"))
    args = parser.parse_args(argv)
    if args.action == "build":
        result = build_baseline(read_config(Path("configs/dataset_preparation.json")), Path("outputs/dataset_audit"),
                                Path("outputs/quality_review"), Path("reviews/phase2d_visual_review.json"),
                                json.loads(args.recipe.read_text(encoding="utf-8")), args.output)
    elif args.action == "validate":
        result = validate_baseline(args.output)
    else:
        result = package_baseline(args.output, args.recipe, Path("yolo11n.pt"), args.archive)
    print(json.dumps({key: result[key] for key in ("split_images", "split_instances")}, indent=2))
    if "archive_sha256" in result:
        print(json.dumps({key: result[key] for key in ("archive_sha256", "archive_bytes")}, indent=2))
    return 0
