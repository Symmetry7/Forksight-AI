"""Time inference only on local audit samples to inform explicitly unmeasured training budgets."""

import json
from pathlib import Path
import random
import subprocess
import sys

import cv2
import numpy as np

from factoryshield.artifacts import file_sha256
from factoryshield.dataset import read_config


def create_sample_clip(output: Path) -> Path:
    """Save 30 seeded, square-letterboxed audit images and their identities as a local video."""
    config = read_config(Path("configs/dataset_preparation.json"))
    records = json.loads((output / "image_records.json").read_text(encoding="utf-8"))
    selected = random.Random(42).sample([record for record in records if record["decode_ok"]], 30)
    path = output / "hardware_sample.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (640, 640))
    try:
        if not writer.isOpened():
            raise RuntimeError("MJPEG encoder unavailable.")
        for record in selected:
            frame = cv2.imread(str(config["root"] / record["image"]))
            if frame is None:
                raise ValueError(f"Unreadable sample: {record['image']}")
            height, width = frame.shape[:2]
            scale = 640 / max(height, width)
            resized = cv2.resize(frame, (round(width * scale), round(height * scale)))
            canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
            top, left = (640 - resized.shape[0]) // 2, (640 - resized.shape[1]) // 2
            canvas[top:top + resized.shape[0], left:left + resized.shape[1]] = resized
            writer.write(canvas)
    finally:
        writer.release()
    provenance = {"seed": 42, "training_started": False, "clip_sha256": file_sha256(path),
                  "source_archive_sha256": config["archive_sha256"],
                  "changes": "640-square letterbox, MJPEG; no source labels changed",
                  "images": [{"image": record["image"], "sha256": record["sha256"]} for record in selected]}
    (output / "hardware_sample.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return path


def main() -> int:
    """Reuse isolated inference benchmarks and extrapolate broad CPU-only training scenarios."""
    output = Path("outputs/dataset_audit")
    clip = create_sample_clip(output)
    result_path = output / "hardware_inference.json"
    command = [sys.executable, "scripts/benchmark_models.py", "--models", "yolo11n", "yolo11s",
               "--devices", "cpu", "--video", str(clip), "--image-size", "640", "--threads", "4",
               "--warmup", "5", "--max-frames", "30", "--repeats", "3", "--output", str(result_path)]
    subprocess.run(command, check=True)
    results = json.loads(result_path.read_text(encoding="utf-8"))["results"]
    estimates = {"training_started": False, "epochs": 50, "scenario_training_images": 800,
                 "scenario_validation_images": 200, "measured": "FP32 batch-one inference only, four CPU threads",
                 "method": "50 * (800 * mean_inference_seconds * multiplier + 200 * mean_inference_seconds) * overhead",
                 "assumptions": "Multiplier 3-8 for training relative to prediction; 1.25-2 overhead. Neither is measured. Batch-eight behavior, losses, augmentation, thermal throttling and validation metrics can differ.",
                 "models": {}}
    for model in ("yolo11n", "yolo11s"):
        subset = [result for result in results if result["model"] == model]
        seconds = float(np.mean([result["inference_ms"]["mean"] for result in subset])) / 1000
        estimates["models"][model] = {
            "mean_inference_ms": seconds * 1000,
            "estimate_hours_low": 50 * (800 * seconds * 3 + 200 * seconds) * 1.25 / 3600,
            "estimate_hours_high": 50 * (800 * seconds * 8 + 200 * seconds) * 2 / 3600,
        }
    (output / "training_estimates.json").write_text(json.dumps(estimates, indent=2), encoding="utf-8")
    print(json.dumps(estimates, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
