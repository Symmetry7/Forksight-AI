"""Reproduce detection performance with fixed inputs and isolated model processes."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
import json
import hashlib
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import tempfile
from time import perf_counter

import cv2
import numpy as np
import psutil

from factoryshield.cli import draw_overlay
from factoryshield.artifacts import file_sha256
from factoryshield.local_runtime import disable_external_logging
from factoryshield.detection import create_detector, draw_detections, resolve_model
from factoryshield.metrics import PerformanceMonitor
from factoryshield.video_stream import VideoStream
from factoryshield.tracking import TRACKER_NAMES, TrackerConfig, create_tracker, draw_tracks


def create_synthetic_video(path: Path, frames: int) -> None:
    """Write deterministic 640 x 480 MJPEG footage for pipeline smoke benchmarks."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (640, 480))
    try:
        if not writer.isOpened():
            raise RuntimeError("MJPEG writer is unavailable.")
        for index in range(frames):
            frame = np.full((480, 640, 3), 40, dtype=np.uint8)
            left = (index * 7) % 500
            cv2.rectangle(frame, (left, 200), (left + 80, 350), (80, 160, 220), -1)
            writer.write(frame)
    finally:
        writer.release()


def run_benchmark(model_path: str, video_path: Path, device: str = "cpu",
                  confidence: float = 0.5, image_size: int = 640, warmup: int = 5,
                  max_frames: int = 100, threads: int = 1, tracker_name: str | None = None,
                  tracker_config: TrackerConfig | None = None, start_frame: int = 0) -> dict:
    """Warm one model, reopen identical footage, and time complete headless frame loops."""
    import torch

    if start_frame < 0:
        raise ValueError("Start frame must be nonnegative.")
    if warmup < 1:
        raise ValueError("Use at least one warm-up call to initialize the backend before measurement.")
    disable_external_logging()
    random.seed(0)
    torch.manual_seed(0)
    np.random.seed(0)
    torch.set_num_threads(threads)
    cv2.setNumThreads(threads)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    detector = create_detector(model_path, confidence, device, image_size)
    tracker = (create_tracker(tracker_name, tracker_config) if tracker_config is not None
               else create_tracker(tracker_name)) if tracker_name else None
    weights_path = Path(resolve_model(model_path)).resolve()
    with VideoStream(video_path) as stream:
        for _ in range(start_frame):
            if stream.read() is None:
                raise ValueError("Video ended before the requested benchmark window.")
        first_frame = stream.read()
        if first_frame is None:
            raise RuntimeError("Benchmark video has no frames.")
        resolution = list(first_frame.shape[:2][::-1])
        timebase_fps = stream.source_fps
        if tracker is not None and not timebase_fps:
            raise ValueError("Tracking benchmark requires a video with positive source FPS.")
        for index in range(warmup):
            warm_result = detector.detect(first_frame)
            if tracker is not None:
                tracker.update(warm_result.detections, index + 1, index / timebase_fps)
    if tracker is not None:
        tracker.reset()
    torch.set_num_threads(threads)
    cv2.setNumThreads(threads)
    monitor = PerformanceMonitor(detector.device)
    samples = []
    detection_digest = hashlib.sha256()
    with VideoStream(video_path) as stream:
        for _ in range(start_frame):
            if stream.read() is None:
                raise ValueError("Video ended before the requested benchmark window.")
        while len(samples) < max_frames:
            started = perf_counter()
            frame = stream.read()
            if frame is None:
                break
            result = detector.detect(frame)
            detection_digest.update(json.dumps([asdict(detection) for detection in result.detections],
                                               sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n")
            tracking_ms = None
            if tracker is not None:
                tracked = tracker.update(result.detections, len(samples) + 1, (stream.frame_number - 1) / timebase_fps)
                tracking_ms = tracked.tracking_ms
                rendered = draw_tracks(frame, tracked.tracks)
            else:
                rendered = draw_detections(frame, result.detections)
            draw_overlay(rendered, stream, result.inference_ms, monitor.snapshot, tracking_ms)
            previous_seconds = monitor.snapshot.elapsed_seconds
            snapshot = monitor.record_frame(started)
            samples.append({
                "frame": stream.frame_number,
                "inference_ms": result.inference_ms,
                "end_to_end_ms": (snapshot.elapsed_seconds - previous_seconds) * 1000,
                "objects": len(result.detections),
                "rss_mb": snapshot.rss_mb,
                "tracking_ms": tracking_ms,
            })
    if not samples:
        raise RuntimeError("No benchmark frames were processed.")
    latencies = [sample["inference_ms"] for sample in samples]
    gpu_name = (torch.cuda.get_device_name(detector.device)
                if detector.device != "cpu" else None)
    tracking_latencies = [sample["tracking_ms"] for sample in samples if sample["tracking_ms"] is not None]
    return {
        "status": "ok", "model": model_path, "model_sha256": file_sha256(weights_path),
        "video_sha256": file_sha256(video_path), "device": detector.device,
        "gpu_name": gpu_name, "supported_classes": list(detector.supported_classes),
        "missing_targets": sorted({"pedestrian", "forklift"} - set(detector.supported_classes)),
        "tracker": tracker_name, "detections_sha256": detection_digest.hexdigest(),
        "tracker_configuration": asdict(tracker.config) if tracker is not None else None,
        "tracking_ms": ({"mean": float(np.mean(tracking_latencies)), "median": float(np.median(tracking_latencies)),
                         "p95": float(np.percentile(tracking_latencies, 95))} if tracking_latencies else None),
        "configuration": {"confidence": confidence, "image_size": image_size,
                          "warmup": warmup, "max_frames": max_frames, "start_frame": start_frame,
                          "threads": threads, "seed": 0, "batch": 1,
                          "effective_torch_threads": int(torch.get_num_threads()),
                          "effective_opencv_threads": cv2.getNumThreads(),
                          "iou": 0.7, "max_detections": 300,
                          "precision": "float32", "video_resolution": resolution},
        "environment": {
            "python": platform.python_version(), "platform": platform.platform(),
            "processor": platform.processor(), "logical_cpus": psutil.cpu_count(),
            "system_ram_mb": psutil.virtual_memory().total / (1024 ** 2),
            "torch_cuda": torch.version.cuda,
            "packages": {name: version(name) for name in
                         ("factoryshield", "torch", "torchvision", "ultralytics",
                          "numpy", "opencv-python", "psutil")},
        },
        "inference_ms": {"mean": float(np.mean(latencies)),
                         "median": float(np.median(latencies)),
                         "p95": float(np.percentile(latencies, 95))},
        "pipeline": asdict(monitor.snapshot), "samples": samples,
    }


def build_parser() -> argparse.ArgumentParser:
    """Define fixed benchmark conditions, model/device comparisons, and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["yolo11n", "yolo11s"])
    parser.add_argument("--devices", nargs="+", default=["cpu"])
    parser.add_argument("--video", type=Path, help="local video; default: deterministic synthetic clip")
    parser.add_argument("--confidence", type=float, default=0.5)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--max-frames", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--trackers", nargs="+", choices=TRACKER_NAMES,
                        help="optionally benchmark detection + tracking + trails instead of detection alone")
    parser.add_argument("--output", type=Path, default=Path("outputs/benchmarks/results.json"))
    parser.add_argument("--allow-download", action="store_true",
                        help="allow missing YOLO11n/s pretrained weights to download")
    parser.add_argument("--worker-output", type=Path, help=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run each model/device/repeat in a fresh process and save successes and failures."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if (args.warmup < 1 or args.max_frames < 1 or args.repeats < 1 or args.threads < 1
            or args.image_size <= 0 or args.image_size % 32
            or not np.isfinite(args.confidence) or not 0 <= args.confidence <= 1):
        parser.error("Use positive warmup/counts, a size divisible by 32, and confidence in [0, 1].")
    if args.video is not None and not args.video.is_file():
        parser.error(f"Video file does not exist: {args.video}")
    if args.worker_output is not None:
        if (len(args.models) != 1 or len(args.devices) != 1 or args.video is None
                or (args.trackers is not None and len(args.trackers) != 1)):
            parser.error("A worker requires one model, one device, and a video.")
        try:
            result = run_benchmark(args.models[0], args.video, args.devices[0],
                                   args.confidence, args.image_size, args.warmup,
                                   args.max_frames, args.threads, args.trackers[0] if args.trackers else None)
            args.worker_output.write_text(json.dumps(result, indent=2, allow_nan=False),
                                           encoding="utf-8")
            return 0
        except (OSError, ValueError, RuntimeError, cv2.error) as error:
            print(f"Benchmark error: {error}", file=sys.stderr)
            return 1
    for model in args.models:
        path = Path(resolve_model(model))
        downloadable = str(path) in ("yolo11n.pt", "yolo11s.pt") and args.allow_download
        if not path.is_file() and not downloadable:
            parser.error(f"Missing weights: {path}. Supply a local file or use --allow-download for presets.")
    report = {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
              "input": str(args.video.resolve()) if args.video else "synthetic MJPEG 640x480",
              "scope": "decode + inference + boxes + overlay + sampled memory; no GUI or accuracy evaluation",
              "results": []}
    with tempfile.TemporaryDirectory() as directory:
        video_path = args.video.resolve() if args.video else Path(directory) / "synthetic.avi"
        if args.video is None:
            create_synthetic_video(video_path, args.max_frames)
        for model in args.models:
            for device in args.devices:
                jobs = [(repeat, name) for repeat in range(1, args.repeats + 1)
                        for name in ((args.trackers if repeat % 2 else list(reversed(args.trackers)))
                                     if args.trackers else [None])]
                for repeat, tracker_name in jobs:
                    result_path = Path(directory) / "worker.json"
                    command = [sys.executable, "-m", "factoryshield.benchmark", "--models", model,
                               "--devices", device, "--video", str(video_path),
                               "--confidence", str(args.confidence), "--image-size", str(args.image_size),
                               "--warmup", str(args.warmup), "--max-frames", str(args.max_frames),
                               "--threads", str(args.threads), "--worker-output", str(result_path)]
                    if tracker_name is not None:
                        command.extend(["--trackers", tracker_name])
                    environment = os.environ.copy()
                    environment.update({"OMP_NUM_THREADS": str(args.threads),
                                        "MKL_NUM_THREADS": str(args.threads), "PYTHONHASHSEED": "0",
                                        "YOLO_OFFLINE": "true",
                                        "YOLO_CONFIG_DIR": str((args.output.parent / "ultralytics_config").resolve())})
                    Path(environment["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)
                    worker = subprocess.run(command, capture_output=True, text=True, env=environment)
                    if worker.returncode == 0:
                        result = json.loads(result_path.read_text(encoding="utf-8"))
                        label = f" / {tracker_name}" if tracker_name else ""
                        print(f"{model} / {device}{label} / repeat {repeat}: "
                              f"{result['pipeline']['end_to_end_fps']:.1f} FPS, "
                              f"{result['inference_ms']['median']:.1f} ms median", flush=True)
                    else:
                        result = {"status": "error", "model": model, "device": device,
                                  "error": worker.stderr.strip() or worker.stdout.strip()}
                        print(f"{model} / {device}: failed", file=sys.stderr)
                    result["repeat"] = repeat
                    result["tracker"] = tracker_name
                    report["results"].append(result)
    report["scope"] = "decode + inference + optional tracker/trails + boxes + overlay + sampled memory; no GUI or accuracy evaluation"
    comparisons = {}
    for result in report["results"]:
        if result["status"] == "ok" and "detections_sha256" in result:
            comparisons.setdefault((result["model"], result["device"]), set()).add(result["detections_sha256"])
    report["identical_detection_inputs"] = {f"{model}/{device}": len(digests) == 1
                                            for (model, device), digests in comparisons.items()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Report: {args.output}")
    return 1 if (any(result["status"] != "ok" for result in report["results"])
                 or not all(report["identical_detection_inputs"].values())) else 0


if __name__ == "__main__":
    raise SystemExit(main())
