"""Bounded local CPU video smoke benchmark for the Phase 7 pipeline; never downloads or trains a model."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from factoryshield.artifacts import file_sha256
from factoryshield.dashboard_api import ROOT, SessionConfig
from factoryshield.dashboard_pipeline import LIMITATIONS, ResearchPipeline, source_catalog


def main() -> None:
    """Warm up five frames, measure a bounded sample and save new-only results with source/model provenance."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument("--source", default="warehouse_camera_0")
    parser.add_argument("--tracker", choices=("bytetrack", "botsort"), default="bytetrack")
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    if not 5 <= arguments.frames <= 300:
        parser.error("Use 5..300 measured frames; the experiment is intentionally bounded.")
    if arguments.output.exists():
        parser.error("Output already exists. Choose a new path to preserve previous measurements.")
    catalog = source_catalog(ROOT)
    if arguments.source not in catalog:
        parser.error("Choose a locally available catalog source; no downloads are supported.")
    config = SessionConfig(mode="video", source_id=arguments.source, tracker=arguments.tracker).model_dump()
    initialized = perf_counter()
    pipeline = ResearchPipeline(config, ROOT, catalog)
    latencies, frames = [], []
    try:
        for _ in range(5):
            if pipeline.step() is None:
                raise RuntimeError("Source ended during warm-up.")
        startup_s = perf_counter() - initialized
        started = perf_counter()
        for _ in range(arguments.frames):
            state = pipeline.step()
            if state is None:
                raise RuntimeError("Source ended before the requested sample completed.")
            assert not state["calibrated"] and state["risk"]["level"] == "UNKNOWN"
            assert all(item["speed_m_s"] is None and not item["predictions"] for item in state["objects"])
            frames.append({"frame_number": state["frame_number"], "timestamp_s": state["timestamp_s"],
                           "objects": len(state["objects"]), "risk": state["risk"]["level"]})
            latencies.append(state["metrics"]["inference_ms"])
        elapsed = perf_counter() - started
        report = {"created_utc": datetime.now(timezone.utc).isoformat(), "config": config,
            "scope": "CPU capture + detect + track + draw + JPEG + risk gating; excludes HTTP/browser, no pacing",
            "provenance": pipeline.provenance, "warmup_frames": 5, "startup_and_warmup_s": startup_s,
            "measured_frames": len(frames), "elapsed_s": elapsed, "end_to_end_cpu_fps": len(frames) / elapsed,
            "inference_median_ms": float(np.median(latencies)), "inference_p95_ms": float(np.percentile(latencies, 95)),
            "rss_mib": pipeline.monitor.snapshot.rss_mb, "peak_sampled_rss_mib": pipeline.monitor.snapshot.peak_sampled_rss_mb,
            "model_sha256": file_sha256(ROOT / "models/factoryshield_phase2e_best.pt"),
            "source_sha256": file_sha256(catalog[arguments.source]["path"]), "frames": frames,
            "limitations": list(LIMITATIONS), "physical_webcam_tested": False}
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        with arguments.output.open("x", encoding="utf-8") as output:
            json.dump(report, output, indent=2, allow_nan=False)
        print(json.dumps({key: report[key] for key in ("end_to_end_cpu_fps", "inference_median_ms", "inference_p95_ms", "rss_mib")}, indent=2))
    finally:
        pipeline.close()


if __name__ == "__main__":
    main()
