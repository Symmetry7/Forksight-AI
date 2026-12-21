"""Run the explicitly acknowledged preliminary YOLO11n experiment on CUDA only, then export measured results."""

import csv
import gc
from importlib.metadata import version
import json
import math
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np

from factoryshield.artifacts import file_sha256
from factoryshield.baseline_dataset import PROFILE, validate_baseline, write_json
from factoryshield.dataset import CLASS_NAMES
from factoryshield.detection import load_model
from factoryshield.evaluation import summarize_accuracy
from factoryshield.fine_tuning import configure_runtime, environment_details
from factoryshield.local_runtime import disable_external_logging


AUTHORIZATION = "RUN_PHASE2E_PRELIMINARY_GPU_BASELINE"


def require_cuda() -> dict:
    """Reject CPU fallback before loading a model and record actual GPU/RAM capability."""
    import torch
    import psutil

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required. Local CPU training is forbidden by this workflow.")
    gpu = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info(0)
    if gpu.total_memory < 8 * 1024 ** 3 or free < 4 * 1024 ** 3:
        raise RuntimeError("Use a GPU with >=8 GiB total / >=4 GiB currently free VRAM for the batch-four baseline.")
    return {"gpu_name": gpu.name, "total_vram_bytes": total, "free_vram_bytes": free,
            "torch_version": torch.__version__, "cuda_runtime": torch.version.cuda,
            "ram_available_bytes": psutil.virtual_memory().available,
            "python": sys.version, "environment": environment_details()}


def read_loss_history(path: Path) -> list[dict]:
    """Read actual epoch losses and reject incomplete or nonfinite training-result CSVs."""
    with path.open(newline="", encoding="utf-8-sig") as source:
        rows = [{key.strip(): value.strip() for key, value in row.items()} for row in csv.DictReader(source)]
    required = ["epoch"] + [f"{split}/{loss}_loss" for split in ("train", "val") for loss in ("box", "cls", "dfl")]
    if not rows or any(key not in rows[0] for key in required):
        raise ValueError("Training results lack epoch/train/validation loss columns.")
    history = [{key: float(row[key]) for key in required} for row in rows]
    if any(not math.isfinite(value) for row in history for value in row.values()):
        raise ValueError("Nonfinite loss history; do not present the run as successful.")
    return history


def plot_loss_curves(history: list[dict], path: Path) -> None:
    """Render actual train/validation box, class and DFL curves without an additional plotting dependency."""
    canvas = np.full((1050, 1400, 3), 255, np.uint8)
    max_epoch = max(row["epoch"] for row in history)
    cv2.putText(canvas, "PRELIMINARY publisher validation - unknown provenance", (40, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 20, 20), 1, cv2.LINE_AA)
    for index, loss in enumerate(("box", "cls", "dfl")):
        left, top, right, bottom = 110, 100 + index * 310, 1310, 340 + index * 310
        maximum = max(row[f"{split}/{loss}_loss"] for row in history for split in ("train", "val"))
        maximum = max(maximum * 1.05, 0.000001)
        cv2.rectangle(canvas, (left, top), (right, bottom), (60, 60, 60), 1)
        cv2.putText(canvas, f"{loss} loss | y: 0..{maximum:.4g} | x: epoch 1..{max_epoch:g}",
                    (left, top - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1, cv2.LINE_AA)
        for split, color in (("train", (220, 90, 30)), ("val", (20, 120, 220))):
            points = np.array([[round(left + (row["epoch"] - 1) / max(1, max_epoch - 1) * (right - left)),
                                round(bottom - row[f"{split}/{loss}_loss"] / maximum * (bottom - top))]
                               for row in history], dtype=np.int32)
            cv2.polylines(canvas, [points], False, color, 2, cv2.LINE_AA)
            for point in points:
                cv2.circle(canvas, tuple(point), 2, color, -1)
            cv2.putText(canvas, split, (left + (0 if split == "train" else 110), bottom + 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    if not cv2.imwrite(str(path), canvas):
        raise OSError("Could not save loss curves.")


def plot_confusion(matrix: np.ndarray, path: Path) -> None:
    """Save count-based confusion heatmap with true columns, predicted rows and an explicit background class."""
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or (matrix < 0).any():
        raise ValueError("Expected a finite, nonnegative 3x3 two-class/background confusion matrix.")
    canvas = np.full((650, 850, 3), 255, np.uint8)
    names = CLASS_NAMES + ["background"]
    cv2.putText(canvas, "PRELIMINARY confusion counts (predicted rows / true columns)", (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.57, (0, 0, 0), 1, cv2.LINE_AA)
    maximum = max(1, float(matrix.max()))
    for row in range(3):
        cv2.putText(canvas, names[row], (15, 180 + row * 145), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
        cv2.putText(canvas, names[row], (195 + row * 200, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
        for column in range(3):
            left, top = 175 + column * 200, 120 + row * 145
            strength = float(matrix[row, column]) / maximum
            color = (245, round(245 - 145 * strength), round(245 - 195 * strength))
            cv2.rectangle(canvas, (left, top), (left + 195, top + 140), color, -1)
            cv2.putText(canvas, f"{matrix[row, column]:g}", (left + 50, top + 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
    if not cv2.imwrite(str(path), canvas):
        raise OSError("Could not save confusion matrix.")


def export_results(run: Path, evaluation: dict, dataset: Path, output: Path) -> dict:
    """Export only real produced checkpoints, metrics and curves; never synthesize an untrained best.pt."""
    best, last = run / "weights/best.pt", run / "weights/last.pt"
    if not best.is_file() or not last.is_file() or output.exists():
        raise ValueError("Actual best/last checkpoints are required and export must be new.")
    history = read_loss_history(run / "results.csv")
    output.mkdir(parents=True)
    for source, name in ((best, "best.pt"), (last, "last.pt"), (run / "results.csv", "results.csv")):
        shutil.copyfile(source, output / name)
    plot_loss_curves(history, output / "loss_curves.png")
    plot_confusion(np.asarray(evaluation["confusion_matrix"]["counts"]), output / "confusion_matrix.png")
    write_json(output / "metrics.json", evaluation)
    with (output / "per_class_metrics.csv").open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=["class", "precision", "recall", "mAP50", "mAP50_95"])
        writer.writeheader()
        writer.writerows({"class": name, **values} for name, values in evaluation["accuracy"]["per_class"].items())
    for name in ("manifest.json", "changes.json", "exclusions.json", "ATTRIBUTION.txt", "LICENSE.txt"):
        shutil.copyfile(dataset / name, output / ("dataset_" + name))
    export = {"weights": "best.pt", "best_sha256": file_sha256(output / "best.pt"),
              "names": CLASS_NAMES, "image_size": 640, "preliminary": True,
              "independent_test_metrics": None, "warning": "Unknown origin and uncertified scene independence; not safety/deployment validation."}
    write_json(output / "inference_manifest.json", export)
    return export


def run_gpu_baseline(bundle_root: Path, output: Path, authorization: str, acknowledge_preliminary: bool) -> dict:
    """Train YOLO11n for 30 epochs on CUDA only, evaluate publisher validation and create local-download artifacts."""
    if authorization != AUTHORIZATION or acknowledge_preliminary is not True:
        raise PermissionError("Explicit GPU-run authorization and preliminary-evaluation acknowledgment required.")
    hardware = require_cuda()
    if output.exists():
        raise FileExistsError("Use a new experiment output directory; resume/overwrite is not automatic.")
    dataset = bundle_root / "dataset"
    manifest = validate_baseline(dataset)
    recipe_path, weights = bundle_root / "training_recipe.json", bundle_root / "weights/yolo11n.pt"
    bundle = json.loads((bundle_root / "bundle_manifest.json").read_text(encoding="utf-8"))
    if (file_sha256(recipe_path) != bundle["members"]["training_recipe.json"]
            or file_sha256(dataset / "manifest.json") != bundle["dataset_manifest_sha256"]):
        raise ValueError("Packaged recipe or dataset manifest changed.")
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    parameters = dict(recipe["parameters"])
    if (recipe["profile"] != PROFILE or parameters["epochs"] != 30 or parameters["imgsz"] != 640
            or parameters["device"] != "cuda:0" or parameters["batch"] != 4
            or parameters["seed"] != 42 or parameters["save"] is not True
            or file_sha256(weights) != recipe["pretrained_sha256"]):
        raise ValueError("Baseline must retain the packaged 30-epoch/640/batch4/seed42 CUDA-only recipe and weights.")
    if version("ultralytics") != "8.4.250":
        raise RuntimeError("Install the packaged pinned Ultralytics version before the experiment.")
    output.mkdir(parents=True)
    run = output / "training/yolo11n_baseline_seed42"
    parameters.update({"data": str((dataset / "data.yaml").resolve()), "project": str(run.parent.resolve()),
                       "name": run.name})
    disable_external_logging()
    configure_runtime(parameters["seed"])
    write_json(output / "experiment.json", {"parameters": parameters, "hardware": hardware,
               "recipe_sha256": file_sha256(recipe_path), "pretrained_sha256": file_sha256(weights),
               "dataset_manifest_sha256": file_sha256(dataset / "manifest.json"),
               "preliminary": True, "status": "training_authorized", "split_images": manifest["split_images"]})
    model = load_model(str(weights.resolve()))
    if model.task != "detect":
        raise ValueError("Use a detection checkpoint.")
    model.train(**parameters)
    best = run / "weights/best.pt"
    if not best.is_file():
        raise FileNotFoundError("Training did not produce best.pt; do not invent an export.")
    history = read_loss_history(run / "results.csv")
    if len(history) != 30 or [row["epoch"] for row in history] != list(range(1, 31)):
        raise RuntimeError("The 30-epoch experiment is incomplete; retain checkpoints but do not claim a completed export.")
    del model
    gc.collect()
    import torch

    torch.cuda.empty_cache()
    best_model = load_model(str(best.resolve()))
    names = best_model.names
    names = [names[index] for index in range(len(names))] if isinstance(names, dict) else names
    if best_model.task != "detect" or [name.casefold() for name in names] != CLASS_NAMES:
        raise ValueError("Trained checkpoint must contain exactly person/forklift in the correct order.")
    metrics = best_model.val(data=str((dataset / "data.yaml").resolve()), split="val", device="cuda:0",
                             imgsz=640, batch=4, workers=0, conf=0.001, iou=0.7, max_det=300,
                             quantize="fp32", rect=False, augment=False, plots=True,
                             project=str((output / "evaluation").resolve()), name="preliminary_val", exist_ok=False)
    evaluation = {"preliminary": True, "split": "publisher_val_after_quarantine",
                  "independent_test_available": False, "provenance": "unknown",
                  "accuracy": summarize_accuracy(metrics), "weights_sha256": file_sha256(best),
                  "validation_confidence_floor": 0.001, "NMS_iou": 0.7,
                  "confusion_matrix": {"counts": np.asarray(metrics.confusion_matrix.matrix).tolist(),
                                       "rows": "predicted", "columns": "true", "labels": CLASS_NAMES + ["background"],
                                       "confidence": 0.001, "matching_iou": 0.5},
                  "warning": "Same validation selects best checkpoint; results are preliminary, not independent test performance."}
    export = export_results(run, evaluation, dataset, output / "export")
    shutil.copyfile(output / "experiment.json", output / "export/experiment.json")
    shutil.copyfile(recipe_path, output / "export/training_recipe.json")
    frozen = {name: version(name) for name in ("ultralytics", "torch", "torchvision", "numpy", "opencv-python", "Pillow", "psutil")}
    write_json(output / "export/environment.json", frozen)
    shutil.make_archive(str(output / "factoryshield_phase2e_results"), "zip", root_dir=output / "export")
    write_json(output / "completion.json", {"status": "trained_evaluated_exported", "preliminary": True, **export})
    return evaluation
