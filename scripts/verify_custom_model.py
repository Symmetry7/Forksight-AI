"""Create a reproducible validation-image slideshow and exercise the integrated custom detector on CPU."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random

import cv2
import numpy as np

from factoryshield.artifacts import file_sha256
from factoryshield.baseline_dataset import write_json
from factoryshield.local_runtime import disable_external_logging
from factoryshield.detection import Detection, create_detector, draw_detections


def letterbox(frame: np.ndarray, size: int = 640) -> np.ndarray:
    """Fit an image into a square without stretching the objects being detected."""
    height, width = frame.shape[:2]
    scale = size / max(height, width)
    resized = cv2.resize(frame, (round(width * scale), round(height * scale)))
    canvas = np.full((size, size, 3), 114, np.uint8)
    top, left = (size - resized.shape[0]) // 2, (size - resized.shape[1]) // 2
    canvas[top:top + resized.shape[0], left:left + resized.shape[1]] = resized
    return canvas


def select_images(dataset: Path) -> list[dict]:
    """Select 20 forklift-positive and 20 person-only validation images with seed 42 and verify their bytes."""
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    groups = {"forklift_positive": [], "person_only": []}
    for record in manifest["files"]:
        if record["split"] != "val":
            continue
        label = dataset / record["label"]
        if file_sha256(label) != record["label_sha256"]:
            raise ValueError(f"Changed label: {label}")
        classes = {int(row.split()[0]) for row in label.read_text().splitlines() if row.strip()}
        group = "forklift_positive" if 1 in classes else "person_only"
        if classes:
            groups[group].append({**record, "cohort": group})
    generator = random.Random(42)
    selected = []
    for name, records in groups.items():
        if len(records) < 20:
            raise ValueError(f"Need at least 20 validation images in {name}.")
        selected.extend(generator.sample(sorted(records, key=lambda record: record["image"]), 20))
    for record in selected:
        if file_sha256(dataset / record["image"]) != record["image_sha256"]:
            raise ValueError(f"Changed image: {record['image']}")
    generator.shuffle(selected)
    return selected


def preview_pair(frame: np.ndarray, labels: Path, detections: tuple[Detection, ...], title: str) -> np.ndarray:
    """Show unchanged publisher boxes beside predictions, without interpreting them as expert-verified ground truth."""
    scale = 400 / max(frame.shape[:2])
    resized = cv2.resize(frame, (round(frame.shape[1] * scale), round(frame.shape[0] * scale)))
    annotated = resized.copy()
    height, width = annotated.shape[:2]
    for row in labels.read_text().splitlines():
        class_id, center_x, center_y, box_width, box_height = map(float, row.split())
        left, top = round((center_x - box_width / 2) * width), round((center_y - box_height / 2) * height)
        right, bottom = round((center_x + box_width / 2) * width), round((center_y + box_height / 2) * height)
        color = (0, 220, 0) if class_id == 0 else (0, 180, 255)
        cv2.rectangle(annotated, (left, top), (right, bottom), color, 2)
        cv2.putText(annotated, "person" if class_id == 0 else "forklift", (left, max(18, top)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    scaled = tuple(Detection(detection.label, detection.confidence,
                            tuple(round(coordinate * scale) for coordinate in detection.box))
                   for detection in detections)
    predicted = draw_detections(resized, scaled)
    pair = np.hstack([letterbox(annotated, 400), letterbox(predicted, 400)])
    header = np.full((40, 800, 3), 255, np.uint8)
    cv2.putText(header, f"#{title}: publisher labels | predictions conf=0.5", (8, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.57, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([header, pair])


def main(argv: list[str] | None = None) -> int:
    """Verify checkpoint identity/classes, render seeded examples and save a 44-frame speed-only diagnostic clip."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/baseline/factoryshield_yolo11n_v1"))
    parser.add_argument("--results", type=Path, default=Path("outputs/phase2f/results"))
    parser.add_argument("--model", type=Path, default=Path("models/factoryshield_phase2e_best.pt"))
    parser.add_argument("--output", type=Path, default=Path("outputs/phase2f/diagnostics"))
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Use a new output directory; existing diagnostics are not overwritten.")
    verification = json.loads((args.results / "verification.json").read_text(encoding="utf-8"))
    if (file_sha256(args.model) != verification["member_sha256"]["best.pt"]
            or file_sha256(args.dataset / "manifest.json") != verification["member_sha256"]["dataset_manifest.json"]):
        raise ValueError("Checkpoint or dataset no longer matches verified results.")
    selected = select_images(args.dataset)
    os.environ.update({"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"})
    configuration = args.output.parent / "ultralytics_config"
    configuration.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(configuration.resolve())
    disable_external_logging()
    import torch

    torch.set_num_threads(4)
    cv2.setNumThreads(4)
    detector = create_detector(str(args.model), confidence=0.5, device="cpu", image_size=640)
    if set(detector.supported_classes) != {"pedestrian", "forklift"}:
        raise ValueError("Custom checkpoint must support both targets, with no vehicle relabeling.")
    detector.detect(np.zeros((640, 640, 3), np.uint8))
    torch.set_num_threads(4)
    cv2.setNumThreads(4)
    args.output.mkdir(parents=True)
    video = args.output / "validation_slideshow.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (640, 640))
    records, pairs = [], []
    preview_counts = Counter()
    try:
        if not writer.isOpened():
            raise RuntimeError("MJPEG video writer unavailable.")
        for record in selected:
            frame = cv2.imread(str(args.dataset / record["image"]))
            if frame is None:
                raise ValueError(f"Unreadable image: {record['image']}")
            result = detector.detect(frame)
            counts = dict(Counter(detection.label for detection in result.detections))
            records.append({"source_index": record["source_index"], "image": record["image"],
                            "image_sha256": record["image_sha256"], "cohort": record["cohort"],
                            "detections": counts, "inference_ms": result.inference_ms})
            if preview_counts[record["cohort"]] < 3:
                pairs.append(preview_pair(frame, args.dataset / record["label"],
                                          result.detections, str(record["source_index"])))
                preview_counts[record["cohort"]] += 1
            writer.write(letterbox(frame))
        blank_counts = []
        for _ in range(4):
            blank = np.zeros((640, 640, 3), np.uint8)
            blank_counts.append(len(detector.detect(blank).detections))
            writer.write(blank)
    finally:
        writer.release()
    preview = np.vstack([np.hstack(pairs[index:index + 2]) for index in range(0, 6, 2)])
    if not cv2.imwrite(str(args.output / "predictions_vs_labels.jpg"), preview):
        raise OSError("Could not save prediction preview.")
    report = {"seed": 42, "confidence": 0.5, "model_sha256": file_sha256(args.model),
              "video_sha256": file_sha256(video), "video_resolution": [640, 640], "video_frames": 44,
              "supported_classes": list(detector.supported_classes), "images": records,
              "synthetic_blank_detections": blank_counts,
              "scope": "20 forklift-positive + 20 person-only publisher validation images and 4 synthetic blanks. Letterboxed MJPEG slideshow, not continuous CCTV, independent test data, or an accuracy benchmark. Preview inference uses original images; benchmark uses encoded square frames."}
    write_json(args.output / "smoke.json", report)
    print(f"Verified {len(records)} images and 4 synthetic blanks. Benchmark input: {video}")
    print(f"Preview: {args.output / 'predictions_vs_labels.jpg'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
