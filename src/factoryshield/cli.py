"""Command-line playback with a small diagnostic overlay."""

import argparse
from contextlib import ExitStack
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np

from factoryshield.video_stream import VideoStream
from factoryshield.detection import DEFAULT_MODEL, create_detector, draw_detections
from factoryshield.metrics import MetricsSnapshot, PerformanceMonitor
from factoryshield.tracking import TRACKER_NAMES, TrackerConfig, create_tracker, draw_tracks
from factoryshield.local_runtime import disable_external_logging


def draw_overlay(frame: np.ndarray, stream: VideoStream,
                 inference_ms: float | None = None,
                 metrics: MetricsSnapshot | None = None,
                 tracking_ms: float | None = None) -> np.ndarray:
    """Return a diagnostic overlay, including separate inference time if enabled."""
    display = frame.copy()
    height, width = frame.shape[:2]
    fps = f"{stream.processing_fps:.1f}" if stream.frame_number > 1 else "warming up"
    labels = [
        f"Resolution: {width} x {height}",
        f"Processing FPS: {fps}",
        f"Frame: {stream.frame_number}",
    ]
    if inference_ms is not None:
        labels.append(f"Inference: {inference_ms:.1f} ms")
    if metrics is not None:
        labels.append(f"End-to-end FPS: {metrics.end_to_end_fps:.1f}")
        labels.append(f"RAM RSS: {metrics.rss_mb:.1f} MiB")
        if metrics.gpu_allocated_mb is not None:
            labels.append(f"GPU tensors: {metrics.gpu_allocated_mb:.1f} MiB")
    if tracking_ms is not None:
        labels.append(f"Tracking: {tracking_ms:.2f} ms")
    for index, label in enumerate(labels):
        position = (10, 25 + index * 25)
        cv2.putText(display, label, position, cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(display, label, position, cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return display


def build_parser() -> argparse.ArgumentParser:
    """Define video source, display, and optional object detection settings."""
    parser = argparse.ArgumentParser(description="ForkSight AI video viewer and detector")
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--camera", type=int, default=0, metavar="INDEX",
                         help="webcam index (default: 0)")
    sources.add_argument("--video", metavar="PATH", help="local video file")
    parser.add_argument("--no-display", action="store_true",
                        help="read all frames without opening a window")
    parser.add_argument("--detect", action="store_true", help="enable object detection")
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help="yolo11n, yolo11s, or custom weights (default: yolo11n.pt)")
    parser.add_argument("--confidence", type=float,
                        help="detection floor in [0,1] (default: 0.5 detection-only, 0.1 with tracking)")
    parser.add_argument("--device", default="cpu", help="inference device, e.g. cpu or 0 for GPU")
    parser.add_argument("--image-size", type=int, default=640,
                        help="inference input size, a positive multiple of 32 (default: 640)")
    parser.add_argument("--track", action="store_true", help="enable class-aware tracking; implies --detect")
    parser.add_argument("--tracker", choices=TRACKER_NAMES, default="bytetrack")
    parser.add_argument("--track-buffer", type=int, default=30, help="lost-track retention in processed frames")
    parser.add_argument("--trail-length", type=int, default=90, help="maximum measured positions per retained ID")
    parser.add_argument("--tracking-fps", type=float, help="explicit file timebase if source FPS is missing or incorrect")
    parser.add_argument("--track-log", help="new JSONL file for timestamped observations; never overwrite")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run capture until EOF or user exit, report errors, and clean up resources."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.confidence is None:
        args.confidence = 0.1 if args.track else 0.5
    if args.camera < 0:
        parser.error("--camera must be zero or greater")
    if not math.isfinite(args.confidence) or not 0 <= args.confidence <= 1:
        parser.error("--confidence must be between 0 and 1")
    if args.image_size <= 0 or args.image_size % 32:
        parser.error("--image-size must be a positive multiple of 32")
    if args.track_buffer < 1 or args.trail_length < 1:
        parser.error("--track-buffer and --trail-length must be positive")
    if args.tracking_fps is not None and (not math.isfinite(args.tracking_fps) or args.tracking_fps <= 0):
        parser.error("--tracking-fps must be finite and positive")
    if args.track_log and not args.track:
        parser.error("--track-log requires --track")
    source = args.video if args.video is not None else args.camera
    window_name = "ForkSight AI - press Q or Esc to quit"
    try:
        with VideoStream(source) as stream, ExitStack() as resources:
            resolution = (
                f"{int(stream.width)} x {int(stream.height)}"
                if stream.width and stream.height else "unavailable"
            )
            print(f"Resolution: {resolution}")
            print(f"Source FPS: {stream.source_fps or 'unavailable'}")
            print(f"Frame count: {stream.frame_count or 'unavailable'}")
            detector = None
            inference_ms = None
            monitor = None
            tracker, tracking_ms, track_log = None, None, None
            timebase_fps = args.tracking_fps or stream.source_fps
            clock_start = perf_counter()
            if args.track:
                if "YOLO_CONFIG_DIR" not in os.environ:
                    configuration = Path("outputs/tracking_runtime").resolve()
                    configuration.mkdir(parents=True, exist_ok=True)
                    os.environ["YOLO_CONFIG_DIR"] = str(configuration)
                disable_external_logging()
            if args.detect or args.track:
                detector = create_detector(args.model, args.confidence, args.device, args.image_size)
                monitor = PerformanceMonitor(detector.device)
                print(f"Detection classes: {', '.join(detector.supported_classes)}")
                if "forklift" not in detector.supported_classes:
                    print("Limitation: this model does not support forklift detection. "
                          "Supply custom weights with a forklift class.", file=sys.stderr)
                if "pedestrian" not in detector.supported_classes:
                    print("Limitation: this model does not support pedestrian detection.",
                          file=sys.stderr)
            if args.track:
                if not stream.is_camera and not timebase_fps:
                    raise ValueError("Tracking a file requires source FPS or an explicit --tracking-fps timebase.")
                tracker = create_tracker(args.tracker, TrackerConfig(buffer_frames=args.track_buffer,
                                                                     history_points=args.trail_length))
                print(f"Tracker: {tracker.name} (class-isolated, observed-only trails)")
                if args.confidence > tracker.config.low_confidence:
                    print("Warning: detection floor removes low-score candidates; use --confidence 0.1 for rescue matching.",
                          file=sys.stderr)
                if args.track_log:
                    Path(args.track_log).parent.mkdir(parents=True, exist_ok=True)
                    track_log = resources.enter_context(open(args.track_log, "x", encoding="utf-8"))
                    track_log.write(json.dumps({"type": "metadata", "tracker": tracker.name,
                                                "config": asdict(tracker.config),
                                                "source": str(source), "model": args.model,
                                                "timestamp_basis": "monotonic arrival" if stream.is_camera else "frame-index / FPS",
                                                "fps": timebase_fps, "coordinates": "observed box centers in image pixels"}) + "\n")
            if not args.no_display:
                cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            while True:
                started = perf_counter()
                frame = stream.read()
                if frame is None:
                    print("End of video.")
                    break
                timestamp_s = perf_counter() - clock_start if stream.is_camera else (
                    (stream.frame_number - 1) / timebase_fps if timebase_fps else 0.0)
                if detector is not None:
                    result = detector.detect(frame)
                    inference_ms = result.inference_ms
                    if tracker is not None:
                        tracked = tracker.update(result.detections, stream.frame_number, timestamp_s)
                        tracking_ms = tracked.tracking_ms
                        if track_log is not None:
                            observations = [{"track_id": track.track_id, "label": track.label, "box": track.box,
                                             "confidence": track.confidence, "position": asdict(track.history[-1])}
                                            for track in tracked.tracks]
                            track_log.write(json.dumps({"type": "frame", "frame": stream.frame_number,
                                                        "timestamp_s": timestamp_s, "tracks": observations,
                                                        "lost_ids": tracked.lost_ids, "expired_ids": tracked.expired_ids},
                                                       allow_nan=False) + "\n")
                        if not args.no_display:
                            frame = draw_tracks(frame, tracked.tracks)
                    elif not args.no_display:
                        frame = draw_detections(frame, result.detections)
                should_stop = False
                if not args.no_display:
                    snapshot = monitor.snapshot if monitor is not None else None
                    cv2.imshow(window_name, draw_overlay(frame, stream, inference_ms, snapshot, tracking_ms))
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), ord("Q"), 27):
                        should_stop = True
                    elif cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                        should_stop = True
                if monitor is not None:
                    monitor.record_frame(started)
                if should_stop:
                    break
            print(f"Frames read: {stream.frame_number}")
            print(f"Processing FPS: {stream.processing_fps:.1f}")
            if inference_ms is not None:
                print(f"Last inference: {inference_ms:.1f} ms")
            if tracking_ms is not None:
                print(f"Last tracking update: {tracking_ms:.2f} ms")
            if monitor is not None:
                snapshot = monitor.snapshot
                print(f"End-to-end FPS: {snapshot.end_to_end_fps:.1f}")
                print(f"RAM RSS: {snapshot.rss_mb:.1f} MiB; "
                      f"peak sampled: {snapshot.peak_sampled_rss_mb:.1f} MiB")
                if snapshot.gpu_allocated_mb is not None:
                    print(f"GPU tensors: {snapshot.gpu_allocated_mb:.1f} MiB; "
                          f"peak: {snapshot.gpu_peak_allocated_mb:.1f} MiB")
        return 0
    except KeyboardInterrupt:
        print("\nStopped by user.")
        return 130
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    finally:
        if not args.no_display:
            cv2.destroyAllWindows()
