"""Plan held-out detection evaluation and separate batch-one inference latency."""

import argparse
import gc
import json
from pathlib import Path

import cv2
import numpy as np

from factoryshield.artifacts import file_sha256
from factoryshield.dataset import CLASS_NAMES, validate_prepared
from factoryshield.detection import create_detector, load_model, resolve_device
from factoryshield.fine_tuning import configure_runtime, environment_details


def summarize_accuracy(metrics) -> dict:
    """Export aggregate/per-class metrics, using null for absent classes rather than imputed AP."""
    per_class = {name: {"precision": None, "recall": None, "mAP50": None, "mAP50_95": None}
                 for name in CLASS_NAMES}
    for index, class_id in enumerate(metrics.box.ap_class_index):
        precision, recall, map50, map95 = metrics.box.class_result(index)
        per_class[CLASS_NAMES[int(class_id)]] = {
            "precision": float(precision), "recall": float(recall),
            "mAP50": float(map50), "mAP50_95": float(map95)}
    return {"precision": float(metrics.box.mp), "recall": float(metrics.box.mr),
            "mAP50": float(metrics.box.map50), "mAP50_95": float(metrics.box.map),
            "per_class": per_class,
            "precision_recall_definition": "Ultralytics validation summary at its maximum-F1 confidence, not deployment confidence"}


def measure_latency(detector, images: list[Path], warmup: int = 3) -> dict:
    """Time batch-one synchronous predictions on held-out images, excluding reads and warm-up."""
    if not images or warmup < 1:
        raise ValueError("Latency measurement requires images and positive warm-up.")
    first = cv2.imread(str(images[0]))
    if first is None:
        raise ValueError(f"Cannot decode latency image: {images[0]}")
    for _ in range(warmup):
        detector.detect(first)
    samples = []
    for image in images:
        frame = cv2.imread(str(image))
        if frame is None:
            raise ValueError(f"Cannot decode latency image: {image}")
        samples.append(detector.detect(frame).inference_ms)
    return {"images": len(samples), "warmup": warmup, "batch": 1,
            "mean_ms": float(np.mean(samples)), "median_ms": float(np.median(samples)),
            "p95_ms": float(np.percentile(samples, 95)), "samples_ms": samples}


def execute_evaluation(weights: Path, data: Path, split: str, device: str,
                       image_size: int, output: Path, latency_images: int) -> dict:
    """Validate a two-class checkpoint on a locked split and save metrics/latency/provenance."""
    manifest = validate_prepared(data)
    if not weights.is_file():
        raise FileNotFoundError(f"Local trained weights are required: {weights}")
    run_name = f"{weights.stem}_{split}"
    if output.exists() or (output.parent / run_name).exists():
        raise FileExistsError("Evaluation output exists; choose a new output path.")
    configure_runtime(42)
    device = resolve_device(device)
    model = load_model(str(weights.resolve()))
    names = model.names
    names = [names[index] for index in range(len(names))] if isinstance(names, dict) else names
    if model.task != "detect" or [name.casefold() for name in names] != CLASS_NAMES:
        raise ValueError("Checkpoint must use class 0 person and class 1 forklift.")
    metrics = model.val(data=str(data.resolve()), split=split, device=device,
                        imgsz=image_size, batch=1, workers=0, conf=0.001, iou=0.7,
                        max_det=300, quantize="fp32", rect=False, augment=False,
                        plots=True, verbose=True, project=str(output.parent.resolve()),
                        name=run_name, exist_ok=False)
    accuracy = summarize_accuracy(metrics)
    backend_speed = {name: float(value) for name, value in metrics.speed.items()}
    del model, metrics
    gc.collect()
    if device != "cpu":
        import torch

        torch.cuda.empty_cache()
    detector = create_detector(str(weights.resolve()), 0.5, device, image_size)
    images = sorted(data.parent / record["image"] for record in manifest["files"]
                    if record["split"] == split)[:latency_images]
    report = {"split": split, "weights_sha256": file_sha256(weights),
              "dataset_manifest_sha256": file_sha256(data.parent / "manifest.json"),
              "device": device, "image_size": image_size, "accuracy": accuracy,
              "validation_backend_ms_per_image": backend_speed,
              "latency": measure_latency(detector, images),
              "latency_confidence": 0.5, "validation_confidence_floor": 0.001,
              "split_instances": manifest["split_instances"][split],
              "environment": environment_details()}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    """Print an evaluation plan by default; run only with local artifacts and --execute."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/prepared/factoryshield/data.yaml"))
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--latency-images", type=int, default=100)
    parser.add_argument("--output", type=Path, default=Path("outputs/evaluation/metrics.json"))
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if args.image_size < 32 or args.image_size % 32 or args.latency_images < 1:
        parser.error("Use an image size divisible by 32 and a positive latency image count.")
    try:
        if args.execute:
            report = execute_evaluation(args.weights, args.data, args.split, args.device,
                                        args.image_size, args.output, args.latency_images)
        else:
            report = {"action": "evaluation_plan", "evaluation_started": False,
                      "weights": str(args.weights), "data": str(args.data), "split": args.split,
                      "device": args.device, "image_size": args.image_size,
                      "metrics": ["precision", "recall", "mAP50", "mAP50_95", "per_class", "latency"],
                      "requirements": "Reviewed local dataset and trained two-class weights; --execute required."}
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0
    except (OSError, ValueError, KeyError, RuntimeError, cv2.error) as error:
        print(f"Evaluation stopped: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
