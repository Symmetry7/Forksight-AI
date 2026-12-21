"""Stage a reviewed cloud copy and enforce explicit authorization before existing training code."""

import json
from pathlib import Path
import shutil

from factoryshield.artifacts import file_sha256
from factoryshield.dataset import CLASS_NAMES, validate_prepared
from factoryshield.fine_tuning import execute_training


def stage_cloud_dataset(source: Path, destination: Path, expected_manifest_sha256: str) -> Path:
    """Relocate only a hash-approved prepared dataset into a new copy, preserving the uploaded original."""
    source, destination = source.resolve(), destination.resolve()
    if not expected_manifest_sha256 or file_sha256(source / "manifest.json") != expected_manifest_sha256:
        raise ValueError("Supply the independently approved manifest SHA-256; do not trust a newly computed replacement.")
    if destination.exists() or destination.is_relative_to(source) or source.is_relative_to(destination):
        raise ValueError("Use a new staging directory outside the uploaded dataset.")
    if any(path.is_symlink() for path in source.rglob("*")):
        raise ValueError("Prepared cloud input must not contain symbolic links.")
    data = json.loads((source / "data.yaml").read_text(encoding="utf-8"))
    expected = {"path": data.get("path"), "names": CLASS_NAMES,
                "train": "images/train", "val": "images/val", "test": "images/test"}
    if data != expected or not isinstance(data["path"], str):
        raise ValueError("Use ForkSight AI's local-only generated schema without YAML download hooks.")
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    source_groups = {}
    for record in manifest["files"]:
        group = record.get("source_group")
        if not group or record["origin"] not in {"real", "synthetic"}:
            raise ValueError("Unknown origin or missing reviewed scene/video identity.")
        if group in source_groups and source_groups[group] != record["split"]:
            raise ValueError("Related source scenes/videos cross split boundaries.")
        source_groups[group] = record["split"]
    shutil.copytree(source, destination)
    data["path"] = str(destination)
    path = destination / "data.yaml"
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    validate_prepared(path)
    relocation = {"original_manifest_sha256": expected_manifest_sha256,
                  "staged_manifest_sha256": file_sha256(destination / "manifest.json"),
                  "source": str(source), "destination": str(destination),
                  "changes": "data.yaml absolute root only; images, labels, manifest, review and attribution unchanged"}
    (destination / "cloud_relocation.json").write_text(json.dumps(relocation, indent=2), encoding="utf-8")
    return path


def run_approved_training(plan: dict, approval: str, quality_approved: bool) -> None:
    """Keep notebook Run-all harmless unless training and dataset-quality approvals are explicit."""
    if approval != "APPROVED_FACTORYSHIELD_YOLO11N_TRAINING" or quality_approved is not True:
        raise PermissionError("Separate training authorization and completed data-quality approval are required.")
    if plan.get("model") != "yolo11n" or plan["parameters"].get("device") != "cuda:0":
        raise ValueError("This cloud workflow requires YOLO11n on an explicitly available CUDA GPU.")
    execute_training(plan)
