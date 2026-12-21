"""Cache genuine custom-detector outputs alongside publisher synthetic 2D tracking GT; use no calibration or 3D fields."""

import argparse
from collections import Counter
from dataclasses import asdict
import json
import os
from pathlib import Path

import cv2
import numpy as np

from factoryshield.artifacts import file_sha256
from factoryshield.baseline_dataset import write_json
from factoryshield.detection import create_detector, draw_detections
from factoryshield.local_runtime import disable_external_logging
from factoryshield.tracking_evaluation import validate_sequence
from factoryshield.video_stream import VideoStream


def visible_targets(items: list[dict], camera: str, width: int, height: int) -> tuple[list[dict], Counter]:
    """Map only Person/Forklift visible boxes to image pixels, recording clipping/degeneracy and shifting IDs by one."""
    targets, adjustments = [], Counter()
    for item in items:
        label = item.get("object type", item.get("object_type", "")).casefold()
        if label not in ("person", "forklift"):
            continue
        boxes = item.get("2d bounding box visible", item.get("2d_bounding_box_visible", {}))
        if camera not in boxes:
            continue
        box = np.asarray(boxes[camera], dtype=float)
        if box.shape != (4,) or not np.isfinite(box).all():
            raise ValueError("Malformed publisher 2D box; do not silently create GT.")
        clipped = np.clip(box, [0, 0, 0, 0], [width, height, width, height])
        if not np.array_equal(clipped, box):
            adjustments["clipped_to_image_bounds"] += 1
        if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
            adjustments["nonpositive_visible_area_excluded"] += 1
            continue
        original_id = item.get("object id", item.get("object_id"))
        if type(original_id) is not int or original_id < 0:
            raise ValueError("Expected nonnegative integer publisher object IDs.")
        targets.append({"id": original_id + 1, "label": label, "box": clipped.tolist()})
    return targets, adjustments


def main() -> int:
    """Verify local hashes and cache a bounded window at a specified resolution without downloading weights."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/public_tracking/nvidia_warehouse020"))
    parser.add_argument("--output", type=Path, default=Path("outputs/phase3/public_sample"))
    parser.add_argument("--model", type=Path, default=Path("models/factoryshield_phase2e_best.pt"))
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--image-size", type=int, default=640)
    args = parser.parse_args()
    if (args.max_frames < 1 or args.start_frame < 0 or args.image_size < 32
            or args.image_size % 32 or args.output.exists()):
        parser.error("Use positive max-frames, nonnegative start, a size divisible by 32 and a new output directory.")
    manifest = json.loads((args.source / "download_manifest.json").read_text(encoding="utf-8"))
    camera_manifest = json.loads((args.source / "camera0000_manifest.json").read_text(encoding="utf-8"))
    video, truth_path = args.source / "Camera_0000.mp4", args.source / "ground_truth.json"
    truth_digest = next(value["sha256"] for key, value in manifest["files"].items() if key.endswith("ground_truth.json"))
    model_manifest = json.loads(args.model.with_suffix(".json").read_text(encoding="utf-8"))
    if (file_sha256(truth_path) != truth_digest or file_sha256(video) != camera_manifest["file"]["sha256"]
            or file_sha256(args.model) != model_manifest["best_sha256"]):
        raise ValueError("Source video, GT or custom weights no longer match their recorded hashes.")
    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    if "0" not in truth:
        raise ValueError("Expected zero-based publisher frame keys; verify annotation/video alignment manually.")
    args.output.mkdir(parents=True)
    configuration = args.output / "ultralytics_config"
    configuration.mkdir()
    os.environ.update({"YOLO_CONFIG_DIR": str(configuration.resolve()), "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"})
    disable_external_logging()
    import torch

    torch.set_num_threads(4)
    cv2.setNumThreads(4)
    detector = create_detector(str(args.model), confidence=0.1, device="cpu", image_size=args.image_size)
    frames, adjustments, counts = [], Counter(), Counter()
    with VideoStream(video) as stream:
        width, height, fps = int(stream.width), int(stream.height), stream.source_fps
        if not fps:
            raise ValueError("Publisher video lacks an FPS timebase.")
        for _ in range(args.start_frame):
            if stream.read() is None:
                raise ValueError("Video ended before the requested window.")
        while len(frames) < args.max_frames:
            frame = stream.read()
            if frame is None:
                raise ValueError("Video ended before the requested fixed prefix.")
            local_frame = len(frames) + 1
            if local_frame == 1:
                for _ in range(5):
                    detector.detect(frame)
                torch.set_num_threads(4)
                cv2.setNumThreads(4)
            original_frame = stream.frame_number - 1
            targets, changes = visible_targets(truth[str(original_frame)], "Camera_0000", width, height)
            adjustments.update(changes)
            counts.update(target["label"] for target in targets)
            result = detector.detect(frame)
            frames.append({"frame": local_frame, "source_frame": original_frame,
                           "timestamp_s": original_frame / fps, "ground_truth": targets,
                           "detections": [asdict(detection) for detection in result.detections]})
            if local_frame in (1, 150):
                annotated = frame.copy()
                for target in targets:
                    left, top, right, bottom = (round(value) for value in target["box"])
                    cv2.rectangle(annotated, (left, top), (right, bottom), (0, 220, 220), 2)
                    cv2.putText(annotated, f"GT {target['label']} {target['id']}", (left, max(22, top - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 220), 2)
                preview = cv2.resize(np.hstack([annotated, draw_detections(frame, result.detections)]), (1920, 540))
                if not cv2.imwrite(str(args.output / f"gt_vs_detection_{local_frame}.jpg"), preview):
                    raise OSError("Could not save alignment preview.")
    sequence = {"schema_version": 1,
                "name": ("NVIDIA_Warehouse020_Camera0000_prefix" if args.start_frame == 0
                         else f"NVIDIA_Warehouse020_Camera0000_start{args.start_frame}"), "kind": "synthetic",
                "fps": fps, "width": width, "height": height, "frames": frames,
                "ground_truth_source": f"NVIDIA PhysicalAI-SmartSpaces {manifest['revision']}; visible 2D boxes only",
                "source_video_sha256": file_sha256(video), "source_gt_sha256": truth_digest,
                "weights_sha256": file_sha256(args.model), "license": "CC-BY-4.0",
                "detector": {"confidence": 0.1, "image_size": args.image_size, "device": "cpu", "precision": "fp32", "threads": 4},
                "source_start_frame": args.start_frame,
                "transformations": f"Source video frame {args.start_frame} -> local frame 1; source object ID + 1; native Person -> person, Forklift -> forklift; clip visible 2D boxes to image; exclude nonpositive visible area; other classes NOT renamed forklifts",
                "annotation_adjustments": dict(adjustments), "gt_counts": dict(counts),
                "real_world_tracking_metrics": None, "scene_independence_from_training": "unverified"}
    validate_sequence(sequence)
    write_json(args.output / "sequence.json", sequence)
    print(f"Cached {len(frames)} consecutive synthetic warehouse frames: GT {dict(counts)}, changes {dict(adjustments)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
