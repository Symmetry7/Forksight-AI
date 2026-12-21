"""Run only the predeclared Phase 3.1 CPU diagnostic on already downloaded synthetic footage."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from factoryshield.artifacts import file_sha256
from factoryshield.baseline_dataset import write_json
from factoryshield.diagnostics import (DETECTOR_FLOORS, TRACKER_PROFILES, cached_digest,
                                      calibration_sweep, evaluate_configuration,
                                      forklift_diagnostics, select_configuration, validate_cache_pair)


def read_json(path: Path) -> dict:
    """Read a local JSON artifact without modifying it."""
    return json.loads(path.read_text(encoding="utf-8"))


def subprocess_checked(command: list[str], environment: dict) -> None:
    """Run each CPU workload serially in a fresh offline process and fail on incomplete evidence."""
    subprocess.run([sys.executable, *command], env=environment, check=True)


def inference_cache(output: Path, start: int, size: int, environment: dict) -> Path:
    """Prepare exactly 300 local frames at floor .1 using the existing verified publisher-GT converter."""
    subprocess_checked(["scripts/prepare_public_tracking_sample.py", "--output", str(output),
                        "--start-frame", str(start), "--image-size", str(size), "--max-frames", "300"], environment)
    return output / "sequence.json"


def benchmark_worker(job_path: Path) -> None:
    """Measure one frozen 120-frame CPU job; model initialization and window skipping remain outside timing."""
    from factoryshield.benchmark import run_benchmark

    job = read_json(job_path)
    result = run_benchmark("models/factoryshield_phase2e_best.pt",
                           Path("data/public_tracking/nvidia_warehouse020/Camera_0000.mp4"),
                           confidence=job["confidence"], image_size=job["size"], warmup=5,
                           max_frames=120, threads=4, tracker_name=job["tracker"],
                           tracker_config=TRACKER_PROFILES[job["profile"]], start_frame=900)
    write_json(job_path.with_suffix(".result.json"), result)


def main() -> int:
    """Freeze the experiment before inference, calibrate, freeze candidates, then evaluate and benchmark without tuning."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/phase3_1"))
    parser.add_argument("--worker-job", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker_job:
        benchmark_worker(args.worker_job)
        return 0
    if args.output.exists():
        parser.error("Choose a new directory; previous diagnostic results must not be overwritten.")
    cache_path = Path("outputs/phase3/public_sample/sequence.json")
    cache = read_json(cache_path)
    if (len(cache["frames"]) != 300 or cache["frames"][0]["source_frame"] != 0
            or cache["frames"][-1]["source_frame"] != 299
            or cache["detector"]["confidence"] != 0.1 or cache["detector"]["image_size"] != 640):
        raise ValueError("Expected the unchanged Phase 3 Camera0000 640px floor-.1 prefix cache.")
    protected_paths = sorted(path for path in Path("outputs/phase3").rglob("*") if path.is_file())
    protected_paths += [Path("data/public_tracking/nvidia_warehouse020") / name
                        for name in ("ground_truth.json", "Camera_0000.mp4", "Camera_0001.mp4")]
    protected_paths += [Path("models/factoryshield_phase2e_best.pt")]
    protected = {str(path): file_sha256(path) for path in protected_paths}
    if (protected[str(Path("models/factoryshield_phase2e_best.pt"))] != cache["weights_sha256"]
            or file_sha256(Path("data/public_tracking/nvidia_warehouse020/Camera_0000.mp4")) != cache["source_video_sha256"]):
        raise ValueError("Existing accuracy cache does not match the local model/video.")
    args.output.mkdir(parents=True)
    plan = {"created_utc": datetime.now(timezone.utc).isoformat(), "schema_version": 1,
            "calibration_source_frames_inclusive": [0, 299], "evaluation_source_frames_inclusive": [900, 1199],
            "sizes": [640, 960], "detector_floors": DETECTOR_FLOORS,
            "tracker_profiles": {name: config.__dict__ for name, config in TRACKER_PROFILES.items()},
            "calibration_combinations_per_resolution": 24,
            "selection": "Calibration tracked macro-F1, then overall IDF1, fewer FP; ties ByteTrack, higher detector floor, higher birth threshold. Evaluation never used to tune.",
            "maximum_new_accuracy_inference_frames": 900, "maximum_timed_inference_frames": 720,
            "timing": "Three candidates, two alternating-order fresh-process repetitions, 120 evaluation-prefix frames each; 5 excluded warmups, CPU FP32 batch1 4 threads seed0.",
            "data": "Publisher synthetic NVIDIA Warehouse020 Camera0000 CC-BY-4.0. Temporal gap only, NOT independent scenes. Related cameras not independent evaluation.",
            "real_world_metrics": None, "protected_sha256": protected}
    write_json(args.output / "plan.json", plan)
    environment = {**os.environ, "YOLO_OFFLINE": "true", "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
                   "PYTHONHASHSEED": "0", "YOLO_CONFIG_DIR": str((args.output / "ultralytics_config").resolve())}
    Path(environment["YOLO_CONFIG_DIR"]).mkdir()
    os.environ.update({key: environment[key] for key in ("YOLO_CONFIG_DIR", "YOLO_OFFLINE", "OMP_NUM_THREADS", "MKL_NUM_THREADS")})
    from factoryshield.local_runtime import disable_external_logging

    disable_external_logging()
    import torch
    import cv2

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    calibration_paths = {640: cache_path,
                         960: inference_cache(args.output / "calibration_960", 0, 960, environment)}
    validate_cache_pair(cache, read_json(calibration_paths[960]))
    calibration, selected = {}, {}
    for size, path in calibration_paths.items():
        sequence = read_json(path)
        rows = calibration_sweep(sequence)
        selected[size] = select_configuration(rows)
        calibration[size] = {"cache": str(path), "cache_sha256": file_sha256(path), "rows": rows,
                             "forklift_diagnostics": forklift_diagnostics(sequence)}
    write_json(args.output / "calibration.json", calibration)
    write_json(args.output / "frozen_selection.json", {"created_utc": datetime.now(timezone.utc).isoformat(),
               "calibration_sha256": file_sha256(args.output / "calibration.json"), "candidates": selected})
    print("Calibration candidates frozen before preparing/scoring the evaluation window.", flush=True)
    evaluation_paths = {size: inference_cache(args.output / f"evaluation_{size}", 900, size, environment)
                        for size in (640, 960)}
    validate_cache_pair(read_json(evaluation_paths[640]), read_json(evaluation_paths[960]))
    evaluation = {}
    for size, path in evaluation_paths.items():
        sequence, choice = read_json(path), selected[size]
        evaluation[size] = {"cache": str(path), "cache_sha256": file_sha256(path),
                            "forklift_diagnostics": forklift_diagnostics(sequence),
                            "selected": evaluate_configuration(sequence, choice["tracker"], choice["profile"], choice["detector_confidence"]),
                            "baseline": evaluate_configuration(sequence, "bytetrack", "baseline", 0.1)}
    write_json(args.output / "evaluation.json", evaluation)
    candidates = {"baseline_640": {"size": 640, "confidence": 0.1, "tracker": "bytetrack", "profile": "baseline"}}
    candidates.update({f"selected_{size}": {"size": size, "confidence": choice["detector_confidence"],
                                           "tracker": choice["tracker"], "profile": choice["profile"]}
                       for size, choice in selected.items()})
    timings = {name: [] for name in candidates}
    for repeat in (1, 2):
        for name in (list(candidates) if repeat == 1 else list(reversed(candidates))):
            job = args.output / f"{name}_repeat{repeat}.json"
            write_json(job, candidates[name])
            subprocess_checked(["scripts/diagnose_phase3_1.py", "--worker-job", str(job)], environment)
            result = read_json(job.with_suffix(".result.json"))
            candidate = candidates[name]
            expected = cached_digest(read_json(evaluation_paths[candidate["size"]]), candidate["confidence"], 120)
            if result["detections_sha256"] != expected or len(result["samples"]) != 120:
                raise ValueError("Timed inference is not identical to the accuracy cache prefix.")
            timings[name].append(result)
            print(f"{name} repeat{repeat}: {result['pipeline']['end_to_end_fps']:.2f} FPS", flush=True)
    summary = {}
    for name, results in timings.items():
        samples = [sample for result in results for sample in result["samples"]]
        summary[name] = {"candidate": candidates[name], "frames": len(samples),
                         "end_to_end_fps": 1000 * len(samples) / sum(item["end_to_end_ms"] for item in samples),
                         "repeat_fps": [item["pipeline"]["end_to_end_fps"] for item in results],
                         "inference_mean_ms": float(np.mean([item["inference_ms"] for item in samples])),
                         "inference_p95_ms": float(np.percentile([item["inference_ms"] for item in samples], 95)),
                         "tracking_mean_ms": float(np.mean([item["tracking_ms"] for item in samples])),
                         "peak_sampled_rss_mb": max(item["rss_mb"] for item in samples)}
    unchanged = all(file_sha256(Path(path)) == digest for path, digest in protected.items())
    write_json(args.output / "summary.json", {"timings": summary, "protected_artifacts_unchanged": unchanged,
               "timed_detections_equal_accuracy_cache": True, "real_world_metrics": None,
               "plan_sha256": file_sha256(args.output / "plan.json"),
               "frozen_selection_sha256": file_sha256(args.output / "frozen_selection.json")})
    if not unchanged:
        raise RuntimeError("A protected earlier artifact changed during the experiment.")
    print(f"Completed bounded diagnostics: {args.output}; prior artifacts unchanged.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
