"""Replay identical detections into isolated tracking workers; keep identity accuracy separate from detector throughput."""

import argparse
from dataclasses import asdict
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import cv2
import numpy as np

from factoryshield.artifacts import file_sha256
from factoryshield.baseline_dataset import write_json
from factoryshield.local_runtime import disable_external_logging
from factoryshield.tracking import TRACKER_NAMES, TrackerConfig, create_tracker, draw_tracks
from factoryshield.tracking_evaluation import evaluate_tracking, finalize_identity, frame_detections, validate_sequence
from factoryshield.tracking_scenarios import SCENARIO_NAMES, make_sequence, render_frame


def latency_summary(samples: list[float]) -> dict:
    """Summarize measured update-call latency, excluding construction, rendering and accuracy evaluation."""
    return {"frames": len(samples), "mean_ms": float(np.mean(samples)), "median_ms": float(np.median(samples)),
            "p95_ms": float(np.percentile(samples, 95)), "update_only_fps": 1000 * len(samples) / sum(samples)}


def replay_sequence(sequence: dict, tracker_name: str, config: TrackerConfig) -> dict:
    """Replay every cached detection frame and score only explicit identity ground truth."""
    validate_sequence(sequence)
    inputs = [frame_detections(frame) for frame in sequence["frames"]]
    warmup = create_tracker(tracker_name, config)
    for frame, detections in zip(sequence["frames"][:5], inputs[:5]):
        warmup.update(detections, frame["frame"], frame["timestamp_s"])
    tracker = create_tracker(tracker_name, config)
    predictions, samples = [], []
    for frame, detections in zip(sequence["frames"], inputs):
        started = perf_counter()
        result = tracker.update(detections, frame["frame"], frame["timestamp_s"])
        samples.append((perf_counter() - started) * 1000)
        predictions.append([{"id": track.track_id, "label": track.label, "box": list(track.box)} for track in result.tracks])
    accuracy = None if sequence["kind"] == "detections_only" else evaluate_tracking(sequence, predictions)
    return {"name": sequence["name"], "kind": sequence["kind"], "latency": latency_summary(samples),
            "accuracy": accuracy, "update_ms": samples, "predictions": predictions}


def save_preview(sequence: dict, name: str, config: TrackerConfig, output: Path) -> None:
    """Render a separate untimed synthetic replay with IDs and observed-only trails for visual inspection."""
    tracker = create_tracker(name, config)
    video = output / f"{name}_occlusion.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), sequence["fps"],
                             (sequence["width"], sequence["height"]))
    try:
        if not writer.isOpened():
            raise RuntimeError("MJPEG encoder unavailable.")
        for frame in sequence["frames"]:
            result = tracker.update(frame_detections(frame), frame["frame"], frame["timestamp_s"])
            rendered = draw_tracks(render_frame(sequence, frame), result.tracks)
            writer.write(rendered)
            if frame["frame"] == 40:
                if not cv2.imwrite(str(output / f"{name}_trails.png"), rendered):
                    raise OSError("Could not save tracking preview.")
    finally:
        writer.release()


def worker(sequence_paths: list[Path], tracker_name: str, config: TrackerConfig, output: Path) -> dict:
    """Measure one tracker in a fresh process with fixed threads and no model loading/network access."""
    disable_external_logging()
    import torch

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    results = []
    for path in sequence_paths:
        sequence = json.loads(path.read_text(encoding="utf-8"))
        result = replay_sequence(sequence, tracker_name, config)
        result["input_sha256"] = file_sha256(path)
        results.append(result)
    combined = [sample for result in results for sample in result["update_ms"]]
    annotated = [result["accuracy"]["overall"] for result in results if result["accuracy"] is not None]
    totals = {key: sum(result[key] for result in annotated) for key in annotated[0]
              if key not in ("IDF1", "IDP", "IDR")} if annotated else None
    report = {"tracker": tracker_name, "configuration": asdict(config), "sequences": results,
              "tracking_only_latency": latency_summary(combined),
              "aggregate_accuracy": finalize_identity(totals) if totals else None,
              "versions": {name: version(name) for name in ("ultralytics", "lap", "numpy", "opencv-python")},
              "real_world_tracking_metrics": None,
              "scope": "Cached detections, no detector/video decoding/rendering in update timing; five warm-up frames on a discarded tracker. Fresh measured tracker starts at frame 1. Single CPU thread. No homography/GMC, ReID or trajectory outputs."}
    write_json(output, report)
    return report


def main(argv: list[str] | None = None) -> int:
    """Generate exact synthetic GT or consume supplied sequences, then compare both adapters using identical hashed inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequences", type=Path, nargs="+", help="existing schema-v1 annotated/detection-cache JSON files")
    parser.add_argument("--output", type=Path, default=Path("outputs/phase3/tracking"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--track-buffer", type=int, default=30)
    parser.add_argument("--worker", choices=TRACKER_NAMES, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.repeats < 1 or args.track_buffer < 1:
        parser.error("Use positive repeats and track buffer.")
    config = TrackerConfig(buffer_frames=args.track_buffer)
    if args.worker:
        worker(args.sequences, args.worker, config, args.output)
        return 0
    if args.output.exists():
        parser.error("Choose a new output directory; existing benchmark evidence is never overwritten.")
    args.output.mkdir(parents=True)
    paths = args.sequences
    if paths is None:
        fixture_root = args.output / "sequences"
        fixture_root.mkdir()
        paths = []
        for name in SCENARIO_NAMES:
            path = fixture_root / (name + ".json")
            write_json(path, make_sequence(name))
            paths.append(path)
    identities = {str(path.resolve()): file_sha256(path) for path in paths}
    configuration = (args.output / "ultralytics_config").resolve()
    configuration.mkdir()
    environment = {**os.environ, "YOLO_OFFLINE": "true", "YOLO_CONFIG_DIR": str(configuration),
                   "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONHASHSEED": "42"}
    reports = []
    for repeat in range(1, args.repeats + 1):
        for name in (TRACKER_NAMES if repeat % 2 else tuple(reversed(TRACKER_NAMES))):
            output = args.output / f"{name}_repeat{repeat}.json"
            command = [sys.executable, "-m", "factoryshield.tracking_benchmark", "--worker", name,
                       "--sequences", *[str(path.resolve()) for path in paths], "--output", str(output),
                       "--track-buffer", str(args.track_buffer)]
            subprocess.run(command, env=environment, check=True)
            result = json.loads(output.read_text(encoding="utf-8"))
            reports.append({"tracker": name, "repeat": repeat, "report": str(output),
                            "latency": result["tracking_only_latency"], "accuracy": result["aggregate_accuracy"]})
            print(f"{name} / repeat {repeat}: {result['tracking_only_latency']['mean_ms']:.3f} ms; "
                  f"IDF1 {result['aggregate_accuracy']['IDF1'] if result['aggregate_accuracy'] else 'unavailable'}", flush=True)
    if identities != {str(path.resolve()): file_sha256(path) for path in paths}:
        raise ValueError("Input detections changed during the comparison.")
    write_json(args.output / "comparison.json", {"input_sha256": identities, "runs": reports,
               "real_world_tracking_metrics": None, "end_to_end_detection_tracking_fps": None,
               "warning": "Tracking-only replay is not detector throughput or real warehouse accuracy."})
    if args.sequences is None:
        os.environ.update({"YOLO_CONFIG_DIR": str(configuration), "YOLO_OFFLINE": "true"})
        disable_external_logging()
        for name in TRACKER_NAMES:
            save_preview(make_sequence("occlusion_and_misses"), name, config, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
