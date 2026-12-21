"""Verify a Phase 2E export without loading pickle checkpoints, then install an explicit custom model."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import shutil
import stat
import sys
from zipfile import BadZipFile, ZipFile

import cv2
import numpy as np

from factoryshield.artifacts import file_sha256
from factoryshield.baseline_dataset import write_json


RESULT_FILES = {
    "best.pt", "last.pt", "results.csv", "metrics.json", "per_class_metrics.csv",
    "confusion_matrix.png", "loss_curves.png", "inference_manifest.json",
    "experiment.json", "training_recipe.json", "environment.json", "dataset_manifest.json",
    "dataset_changes.json", "dataset_exclusions.json", "dataset_ATTRIBUTION.txt", "dataset_LICENSE.txt",
}
METRICS = ("precision", "recall", "mAP50", "mAP50_95")
NAMES = ["person", "forklift"]


def bytes_sha256(payload: bytes) -> str:
    """Identify the exact bytes of an archive member before extraction."""
    return hashlib.sha256(payload).hexdigest()


def read_result_archive(path: Path) -> dict[str, bytes]:
    """Read only the bounded flat export schema, rejecting paths, links, duplicates and bad CRCs."""
    with ZipFile(path) as archive:
        entries = archive.infolist()
        if len(entries) != len(RESULT_FILES) or {entry.filename for entry in entries} != RESULT_FILES:
            raise ValueError("Expected exactly the 16 named Phase 2E export files; no paths or extra members.")
        if sum(entry.file_size for entry in entries) > 128 * 1024 ** 2:
            raise ValueError("Results archive exceeds the 128 MiB uncompressed limit.")
        for entry in entries:
            mode = entry.external_attr >> 16
            if (entry.file_size <= 0 or entry.file_size > 64 * 1024 ** 2
                    or entry.flag_bits & 1 or stat.S_ISLNK(mode)
                    or (stat.S_IFMT(mode) not in (0, stat.S_IFREG))):
                raise ValueError(f"Unsafe or oversized archive member: {entry.filename}")
        return {entry.filename: archive.read(entry) for entry in entries}


def analyze_history(payload: bytes, epochs: int) -> dict:
    """Summarize finite epoch losses and locate the highest recorded validation mAP50-95, not an assumed checkpoint epoch."""
    rows = [{key.strip(): float(value) for key, value in row.items()}
            for row in csv.DictReader(io.StringIO(payload.decode("utf-8-sig"))) if row]
    if (len(rows) != epochs or [row.get("epoch") for row in rows] != list(range(1, epochs + 1))
            or any(not math.isfinite(value) for row in rows for value in row.values())):
        raise ValueError("Expected complete, finite training history with consecutive approved epochs.")
    losses = {}
    for split in ("train", "val"):
        for loss in ("box", "cls", "dfl"):
            key = f"{split}/{loss}_loss"
            values = [row[key] for row in rows]
            if min(values) < 0:
                raise ValueError("Losses cannot be negative.")
            losses[key] = {"first": values[0], "last": values[-1], "minimum": min(values),
                           "minimum_epoch": values.index(min(values)) + 1}
    times = [row["time"] for row in rows]
    if times[0] <= 0 or any(later <= earlier for earlier, later in zip(times, times[1:])):
        raise ValueError("Expected positive, increasing cumulative epoch times.")
    best = max(rows, key=lambda row: row["metrics/mAP50-95(B)"])
    return {"epochs": epochs, "cumulative_training_seconds": times[-1], "losses": losses,
            "highest_csv_map50_95": {"epoch": best["epoch"], "value": best["metrics/mAP50-95(B)"]},
            "checkpoint_epoch": "Not established by the exported CSV; do not equate final epoch with best.pt."}


def verify_results(members: dict[str, bytes], dataset_manifest: Path, recipe_path: Path) -> dict:
    """Cross-check export hashes, approved recipe, per-class metrics, class counts, charts and training completion."""
    documents = {name: json.loads(members[name]) for name in RESULT_FILES if name.endswith(".json")}
    manifest = documents["dataset_manifest.json"]
    recipe = documents["training_recipe.json"]
    experiment = documents["experiment.json"]
    inference = documents["inference_manifest.json"]
    metrics = documents["metrics.json"]
    hashes = {name: bytes_sha256(payload) for name, payload in members.items()}
    if hashes["dataset_manifest.json"] != file_sha256(dataset_manifest):
        raise ValueError("Exported dataset manifest differs from the local approved baseline.")
    if hashes["training_recipe.json"] != file_sha256(recipe_path):
        raise ValueError("Exported recipe differs from the local approved recipe.")
    if (experiment["recipe_sha256"] != hashes["training_recipe.json"]
            or experiment["dataset_manifest_sha256"] != hashes["dataset_manifest.json"]
            or experiment["pretrained_sha256"] != recipe["pretrained_sha256"]
            or experiment["split_images"] != manifest["split_images"]
            or any(experiment["parameters"].get(key) != value for key, value in recipe["parameters"].items())):
        raise ValueError("Experiment metadata does not match the approved dataset/recipe/initial weights.")
    for source_name in ("changes.json", "exclusions.json", "ATTRIBUTION.txt", "LICENSE.txt"):
        if hashes["dataset_" + source_name] != manifest["support_sha256"][source_name]:
            raise ValueError(f"Exported dataset evidence changed: {source_name}")
    if (inference["weights"] != "best.pt" or inference["names"] != NAMES or manifest["names"] != NAMES
            or inference["image_size"] != recipe["parameters"]["imgsz"]
            or inference["best_sha256"] != hashes["best.pt"] or metrics["weights_sha256"] != hashes["best.pt"]
            or hashes["best.pt"] == recipe["pretrained_sha256"]):
        raise ValueError("Trained checkpoint digest, class mapping or image size is inconsistent.")
    if (metrics["preliminary"] is not True or metrics["independent_test_available"] is not False
            or metrics["provenance"] != "unknown" or inference["preliminary"] is not True
            or inference["independent_test_metrics"] is not None
            or metrics["split"] != "publisher_val_after_quarantine"):
        raise ValueError("Results must retain preliminary, unknown-provenance validation limitations.")
    accuracy = metrics["accuracy"]
    if set(accuracy["per_class"]) != set(NAMES):
        raise ValueError("Expected separate person and forklift metrics.")
    for values in [accuracy, *accuracy["per_class"].values()]:
        if any(isinstance(values[key], bool) or not isinstance(values[key], (int, float))
               or not math.isfinite(values[key]) or not 0 <= values[key] <= 1 for key in METRICS):
            raise ValueError("Accuracy metrics must be finite probabilities.")
    for key in METRICS:
        average = sum(accuracy["per_class"][name][key] for name in NAMES) / len(NAMES)
        if not math.isclose(accuracy[key], average, abs_tol=1e-9):
            raise ValueError("Aggregate metrics disagree with the two-class mean.")
    table = list(csv.DictReader(io.StringIO(members["per_class_metrics.csv"].decode("utf-8-sig"))))
    if len(table) != 2 or {row["class"] for row in table} != set(NAMES):
        raise ValueError("Per-class CSV is incomplete or duplicated.")
    for row in table:
        if any(not math.isclose(float(row[key]), accuracy["per_class"][row["class"]][key], abs_tol=1e-9)
               for key in METRICS):
            raise ValueError("Per-class CSV disagrees with metrics.json.")
    confusion = metrics["confusion_matrix"]
    matrix = np.asarray(confusion["counts"], dtype=float)
    if (confusion["rows"] != "predicted" or confusion["columns"] != "true"
            or confusion["labels"] != NAMES + ["background"] or matrix.shape != (3, 3)
            or not np.isfinite(matrix).all() or (matrix < 0).any() or (matrix != np.floor(matrix)).any()
            or matrix[2, 2] != 0 or confusion["confidence"] != metrics["validation_confidence_floor"]
            or confusion["matching_iou"] != 0.5 or metrics["NMS_iou"] != 0.7
            or metrics["validation_confidence_floor"] != 0.001):
        raise ValueError("Invalid confusion matrix orientation, counts or evaluation settings.")
    instances = manifest["split_instances"]["val"]
    for index, name in enumerate(NAMES):
        if int(matrix[:, index].sum()) != instances[name]:
            raise ValueError("Confusion ground-truth totals differ from validation labels.")
    chart_shapes = {}
    for name in ("confusion_matrix.png", "loss_curves.png"):
        chart = cv2.imdecode(np.frombuffer(members[name], np.uint8), cv2.IMREAD_COLOR)
        if chart is None:
            raise ValueError(f"Corrupted chart: {name}")
        chart_shapes[name] = list(chart.shape)
    history = analyze_history(members["results.csv"], recipe["parameters"]["epochs"])
    return {"member_sha256": hashes, "accuracy": accuracy, "history": history,
            "confusion_matrix": confusion, "chart_shapes": chart_shapes,
            "validation_instances": instances, "split_images": manifest["split_images"],
            "training_hardware": experiment["hardware"], "training_environment": documents["environment.json"],
            "warning": "Internal consistency and local evidence verified; hashes are not proof of authenticity or safety. Checkpoints require a trusted source before deserialization. No independent test/provenance/scene verification."}


def import_results(archive_path: Path, output: Path, model_path: Path,
                   dataset_manifest: Path, recipe_path: Path, expected_sha256: str | None = None) -> dict:
    """Verify all artifacts before creating a new results directory and copying best.pt without overwriting models."""
    if output.exists() or model_path.exists() or model_path.with_suffix(".json").exists():
        raise FileExistsError("Use new output/model paths; existing results and models are never overwritten.")
    if model_path.resolve().is_relative_to(output.resolve()):
        raise ValueError("Install the model outside the extracted results directory to keep exported evidence unchanged.")
    archive_sha256 = file_sha256(archive_path)
    if expected_sha256 is not None and archive_sha256 != expected_sha256.casefold():
        raise ValueError("Results ZIP checksum differs from the expected digest.")
    members = read_result_archive(archive_path)
    report = verify_results(members, dataset_manifest, recipe_path)
    if file_sha256(archive_path) != archive_sha256:
        raise ValueError("Results ZIP changed during verification.")
    output.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(output.parent).free < sum(map(len, members.values())) * 2 + 16 * 1024 ** 2:
        raise OSError("Insufficient disk space for extraction and the integrated model copy.")
    output.mkdir()
    for name, payload in members.items():
        (output / name).write_bytes(payload)
    report.update({"status": "verified_and_integrated", "created_utc": datetime.now(timezone.utc).isoformat(),
                   "archive": str(archive_path.resolve()), "archive_sha256": archive_sha256,
                   "model_path": str(model_path.resolve()), "training_started_locally": False})
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with model_path.open("xb") as target:
        target.write(members["best.pt"])
    metadata = json.loads(members["inference_manifest.json"])
    metadata.update({"weights": model_path.name, "source_archive_sha256": archive_sha256,
                     "dataset_manifest_sha256": report["member_sha256"]["dataset_manifest.json"]})
    write_json(model_path.with_suffix(".json"), metadata)
    write_json(output / "verification.json", report)
    return report


def main(argv: list[str] | None = None) -> int:
    """Expose explicit, non-training import paths and print a concise verification result."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/phase2f/results"))
    parser.add_argument("--model", type=Path, default=Path("models/factoryshield_phase2e_best.pt"))
    parser.add_argument("--dataset-manifest", type=Path, default=Path("data/baseline/factoryshield_yolo11n_v1/manifest.json"))
    parser.add_argument("--recipe", type=Path, default=Path("configs/phase2e_baseline.json"))
    parser.add_argument("--expected-sha256", help="previously recorded ZIP checksum; not an authenticity signature")
    args = parser.parse_args(argv)
    try:
        result = import_results(args.archive, args.output, args.model, args.dataset_manifest,
                                args.recipe, args.expected_sha256)
    except (OSError, ValueError, KeyError, TypeError, BadZipFile, cv2.error) as error:
        print(f"Result import failed: {error}", file=sys.stderr)
        return 1
    print(f"Verified {len(result['member_sha256'])} files; installed {args.model}")
    print(f"Verification and training analysis: {args.output / 'verification.json'}")
    return 0
