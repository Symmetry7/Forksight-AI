"""Offline causal validation of calibrated motion baselines, with no training, datasets or collision logic."""

import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path

import cv2
import numpy as np

from factoryshield.artifacts import file_sha256
from factoryshield.baseline_dataset import write_json
from factoryshield.calibration import CalibrationError, FloorCalibration
from factoryshield.calibration_experiment import error_summary
from factoryshield.motion import HORIZONS_S, METHODS, MotionConfig, MotionEstimator, project_observation
from factoryshield.motion_scenarios import SCENARIOS, is_occluded, observation_times, trajectory_state
from factoryshield.virtual_camera import CONTROL_POINTS_M, VirtualCamera


def empty_metrics(scenario: str, noise: int, method: str) -> dict:
    """Allocate metric counters that keep unavailable/tentative outputs in their denominators."""
    return {"scenario": scenario, "pixel_noise_sigma": noise, "method": method, "queries": 0,
            "reliable_velocity_count": 0, "tentative_velocity_count": 0, "unavailable_velocity_count": 0,
            "reasons": Counter(), "velocity_error_m_s": [], "raw_velocity_error_m_s": [],
            "speed_absolute_error_m_s": [], "direction_error_degrees": [],
            "common_reliable_velocity_error_m_s": [], "tentative_velocity_error_m_s": [],
            "stationary_gt_queries": 0, "stationary_gt_with_reliable_estimate": 0,
            "false_moving_on_stationary_gt": 0,
            "predictions": {str(horizon): {"reliable_count": 0, "tentative_count": 0, "unavailable_count": 0,
                             "error_m": [], "tentative_error_m": [], "common_reliable_error_m": [],
                             "reasons": Counter()} for horizon in HORIZONS_S}}


def accumulate_metrics(cell: dict, frame: dict, method: str) -> None:
    """Score current velocity and future endpoints against analytic GT, never injecting that GT into estimator history."""
    current = frame["methods"][method]
    other = frame["methods"][next(name for name in METHODS if name != method)]
    estimate = current["estimate"]
    truth_velocity = np.asarray(frame["truth_velocity_m_s"])
    truth_speed = float(np.linalg.norm(truth_velocity))
    cell["queries"] += 1
    cell["reasons"].update(estimate["reasons"])
    stationary_truth = truth_speed <= MotionConfig().stationary_speed_m_s
    cell["stationary_gt_queries"] += int(stationary_truth)
    if estimate["velocity_m_s"] is None:
        cell["unavailable_velocity_count"] += 1
    else:
        error = float(np.linalg.norm(np.asarray(estimate["velocity_m_s"]) - truth_velocity))
        if estimate["reliable"]:
            cell["reliable_velocity_count"] += 1
            cell["velocity_error_m_s"].append(error)
            cell["raw_velocity_error_m_s"].append(float(np.linalg.norm(np.asarray(estimate["raw_velocity_m_s"]) - truth_velocity)))
            cell["speed_absolute_error_m_s"].append(abs(estimate["speed_m_s"] - truth_speed))
            if other["estimate"]["reliable"]:
                cell["common_reliable_velocity_error_m_s"].append(error)
            if stationary_truth:
                cell["stationary_gt_with_reliable_estimate"] += 1
                cell["false_moving_on_stationary_gt"] += int(not estimate["stationary"])
            elif estimate["direction_degrees"] is not None:
                truth_direction = math.degrees(math.atan2(truth_velocity[1], truth_velocity[0])) % 360
                difference = (estimate["direction_degrees"] - truth_direction + 180) % 360 - 180
                cell["direction_error_degrees"].append(abs(difference))
        else:
            cell["tentative_velocity_count"] += 1
            cell["tentative_velocity_error_m_s"].append(error)
    for index, predicted in enumerate(current["predictions"]):
        metrics = cell["predictions"][str(predicted["horizon_s"])]
        metrics["reasons"].update(predicted["reasons"])
        if predicted["position_m"] is None:
            metrics["unavailable_count"] += 1
            continue
        truth, _ = trajectory_state(frame["scenario"], predicted["timestamp_s"])
        error = float(np.linalg.norm(np.asarray(predicted["position_m"]) - truth))
        if predicted["reliable"]:
            metrics["reliable_count"] += 1
            metrics["error_m"].append(error)
            if other["predictions"][index]["reliable"]:
                metrics["common_reliable_error_m"].append(error)
        else:
            metrics["tentative_count"] += 1
            metrics["tentative_error_m"].append(error)


def finalize_metrics(cell: dict) -> dict:
    """Summarize error arrays without treating missing predictions as zero-error successes or mixing metres with m/s."""
    result = dict(cell)
    for name, values in cell.items():
        if isinstance(values, list):
            result[name] = error_summary(values)
        elif isinstance(values, Counter):
            result[name] = dict(values)
    result["predictions"] = {}
    for horizon, values in cell["predictions"].items():
        result["predictions"][horizon] = {name: error_summary(value) if isinstance(value, list)
                                         else dict(value) if isinstance(value, Counter) else value
                                         for name, value in values.items()}
    return result


def run_experiment(repeats: int = 10, seed: int = 42) -> tuple[dict, list[dict]]:
    """Feed identical noisy calibrated contacts to two causal per-object estimators across seven known trajectories."""
    if type(repeats) is not int or not 1 <= repeats <= 20 or type(seed) is not int or not 0 <= seed < 2 ** 31:
        raise ValueError("Use 1..20 repeats and a nonnegative 32-bit seed.")
    camera = VirtualCamera(40)
    context = dict(camera_id=camera.camera_id, image_size=camera.image_size)
    calibration = FloorCalibration.fit(camera.project_floor(CONTROL_POINTS_M), CONTROL_POINTS_M, **context, seed=seed)
    cells = {(scenario, noise, method): empty_metrics(scenario, noise, method)
             for scenario in SCENARIOS for noise in (0, 1) for method in METHODS}
    records = []
    for scenario_index, scenario in enumerate(SCENARIOS):
        for repeat in range(repeats):
            stream_seed = seed + scenario_index * 1000 + repeat
            times = observation_times(scenario, stream_seed)
            standardized_noise = np.random.default_rng(stream_seed + 100_000).normal(0, 1, (len(times), 2))
            for noise in (0, 1):
                estimators = {name: MotionEstimator(calibration, name) for name in METHODS}
                for index, timestamp in enumerate(times):
                    truth, velocity = trajectory_state(scenario, timestamp)
                    pixel, observation, rejection = None, None, None
                    if is_occluded(scenario, timestamp):
                        rejection = "simulated_occlusion"
                    else:
                        pixel = camera.project_floor([truth])[0] + standardized_noise[index] * noise
                        try:
                            observation = project_observation(calibration, timestamp, pixel, **context, plane_confirmed=True)
                        except CalibrationError as error:
                            rejection = str(error)
                    frame = {"scenario": scenario, "repeat": repeat + 1, "pixel_noise_sigma": noise,
                             "timestamp_s": timestamp, "truth_position_m": truth, "truth_velocity_m_s": velocity,
                             "observed_pixel": pixel.tolist() if pixel is not None else None,
                             "measurement_m": [observation.position.x_m, observation.position.y_m] if observation else None,
                             "observation_rejection": rejection, "methods": {}}
                    for name, estimator in estimators.items():
                        if observation is not None:
                            estimator.add(observation)
                        estimate = estimator.estimate(timestamp)
                        predictions = estimator.predict(estimate)
                        frame["methods"][name] = {"estimate": asdict(estimate),
                                                  "predictions": [asdict(item) for item in predictions]}
                    for name in METHODS:
                        accumulate_metrics(cells[(scenario, noise, name)], frame, name)
                    records.append(frame)
    return {"configuration": {"repeats": repeats, "seed": seed, "scenarios": SCENARIOS,
                               "pixel_noise_sigma": [0, 1], "observed_duration_s": 8,
                               "analytic_gt_duration_s": 11, "horizons_s": HORIZONS_S,
                               "motion_config": asdict(MotionConfig()), "calibration_control_noise_sigma_px": 0,
                               "sampling_seed": "seed + scenario_index*1000 + repeat_index",
                               "pixel_noise_seed": "sampling_seed + 100000; separate stream from irregular sampling",
                               "future_origin": "Latest measured position for both methods; slopes differ. No future input or predicted feedback."},
            "camera": camera.describe(), "calibration": calibration.describe(),
            "results": [finalize_metrics(cell) for cell in cells.values()],
            "query_frames": len(records), "real_world_motion_metrics": None,
            "definitions": {"velocity_error": "Euclidean vector error in m/s against instantaneous analytic velocity.",
                            "trajectory_error": "Euclidean position error in metres at each exact horizon, not path-integrated ADE.",
                            "common_reliable": "Same origin timestamps/horizons with reliable outputs from BOTH methods; inspect coverage.",
                            "tentative": "Numeric short-occlusion coast, flagged unreliable and scored separately.",
                            "uncertainty": "Heuristic reliability gates, NOT calibrated probabilities or confidence intervals."}}, records


def render_trajectories(records: list[dict], scenario: str, target_time_s: float) -> np.ndarray:
    """Draw measured history solid green, forecast dashed orange and validation-only GT future dashed cyan in separate method panels."""
    selected = [frame for frame in records if frame["scenario"] == scenario and frame["repeat"] == 1
                and frame["pixel_noise_sigma"] == 1 and frame["timestamp_s"] <= target_time_s]
    if not selected:
        raise ValueError("No trajectory records for requested preview.")
    last = selected[-1]
    canvas = np.full((840, 1200, 3), (30, 35, 40), np.uint8)
    for panel, method in enumerate(METHODS):
        offset = panel * 600

        def pixel(point) -> tuple[int, int]:
            """Map floor metres to display pixels only, keeping numerical evaluation independent of rendering."""
            return round(offset + 85 + 35 * point[0]), round(720 - 35 * point[1])

        def dashed(start, end, color) -> None:
            """Draw visually distinct forecast/GT segments instead of confusing them with measured trails."""
            start, end = np.asarray(pixel(start)), np.asarray(pixel(end))
            length = float(np.linalg.norm(end - start))
            for distance in np.arange(0, length, 10):
                begin = start + (end - start) * distance / max(length, 1)
                finish = start + (end - start) * min(distance + 5, length) / max(length, 1)
                cv2.line(canvas, tuple(begin.astype(int)), tuple(finish.astype(int)), color, 2, cv2.LINE_AA)

        for horizontal in range(13):
            cv2.line(canvas, pixel((horizontal, 0)), pixel((horizontal, 18)), (75, 75, 75), 1)
            if horizontal % 2 == 0:
                cv2.putText(canvas, str(horizontal), (pixel((horizontal, 0))[0] - 5, 744), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1)
        for vertical in range(19):
            cv2.line(canvas, pixel((0, vertical)), pixel((12, vertical)), (75, 75, 75), 1)
            if vertical % 2 == 0:
                cv2.putText(canvas, str(vertical), (offset + 55, pixel((0, vertical))[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1)
        previous = None
        for frame in selected:
            point = frame["measurement_m"]
            if point is not None:
                if previous is not None:
                    cv2.line(canvas, pixel(previous), pixel(point), (90, 220, 90), 2, cv2.LINE_AA)
                cv2.circle(canvas, pixel(point), 2, (90, 220, 90), -1)
            previous = point
        future = [trajectory_state(scenario, last["timestamp_s"] + horizon)[0] for horizon in np.linspace(0, 3, 31)]
        for start, end in zip(future, future[1:]):
            dashed(start, end, (240, 200, 70))
        result = last["methods"][method]
        previous = result["estimate"]["observed_position_m"]
        for prediction in result["predictions"]:
            point = prediction["position_m"]
            if point is not None:
                if previous is not None:
                    dashed(previous, point, (40, 150, 255))
                cv2.drawMarker(canvas, pixel(point), (40, 150, 255), cv2.MARKER_TILTED_CROSS, 12, 2)
                cv2.putText(canvas, f"{prediction['horizon_s']:g}s", (pixel(point)[0] + 8, pixel(point)[1]),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 180, 255), 1)
            previous = point
        cv2.putText(canvas, method, (offset + 70, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)
        cv2.putText(canvas, f"{scenario} | observed through {last['timestamp_s']:.2f}s", (offset + 25, 59), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1)
        cv2.putText(canvas, "x (m)", (offset + 475, 770), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1)
        cv2.putText(canvas, "y (m)", (offset + 15, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1)
    cv2.putText(canvas, "SYNTHETIC | green solid: observed | orange dashed: CV prediction | cyan dashed: future GT (validation only)",
                (20, 807), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 1)
    cv2.putText(canvas, "Forecasts are hypotheses, never observations. All horizons are relative to the current query time.",
                (20, 831), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1)
    return canvas


def markdown_report(report: dict) -> str:
    """Show paired reliable velocity/endpoint RMSE with common-sample counts and preserve the full diagnostic JSON separately."""
    lines = ["# Phase 5 synthetic motion baseline", "", "No real-world motion validation; no collision risk or alerts.", "",
             "Common reliable origins only; availability differs by method and horizon. Errors never count missing outputs as zero.", "",
             "| Scenario | Noise px | Method | Velocity count | Velocity RMSE m/s | 0.5s RMSE m (n) | 1s | 2s | 3s |",
             "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for row in report["results"]:
        velocity = row["common_reliable_velocity_error_m_s"]
        cells = []
        for horizon in HORIZONS_S:
            stats = row["predictions"][str(horizon)]["common_reliable_error_m"]
            cells.append(f"{stats['rmse']:.4f} ({stats['count']})" if stats["count"] else "undefined (0)")
        value = f"{velocity['rmse']:.4f}" if velocity["count"] else "undefined"
        lines.append(f"| {row['scenario']} | {row['pixel_noise_sigma']} | {row['method']} | {velocity['count']} | {value} | " + " | ".join(cells) + " |")
    lines.extend(["", "See report.json for all-output coverage, stationary mistakes, direction errors, tentative coasting errors and reliability reasons.",
                  "Raw causal measurements/outputs are in observations.jsonl; predictions never enter estimator history.", ""])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Run bounded synthetic-only validation in a new directory and verify preservation of prior pipeline/evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/phase5"))
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.output.exists() or not 1 <= args.repeats <= 20 or not 0 <= args.seed < 2 ** 31:
        parser.error("Use a NEW output directory, 1..20 repeats and a nonnegative 32-bit seed.")
    protected_paths = [Path("src/factoryshield") / name for name in
                       ("video_stream.py", "detection.py", "tracking.py", "cli.py", "benchmark.py",
                        "calibration.py", "virtual_camera.py", "calibration_experiment.py")]
    protected_paths += [path for name in ("phase3", "phase3_1", "phase4")
                        for path in (Path("outputs") / name).rglob("*") if path.is_file()]
    protected = {str(path): file_sha256(path) for path in protected_paths}
    args.output.mkdir(parents=True)
    write_json(args.output / "plan.json", {"created_utc": datetime.now(timezone.utc).isoformat(),
               "repeats": args.repeats, "seed": args.seed, "scenarios": SCENARIOS, "horizons_s": HORIZONS_S,
               "config": asdict(MotionConfig()), "protected_sha256": protected,
               "scope": "Two causal methods, seven trajectories, noise 0/1px, 8s observation plus GT through 11s; no tuning."})
    cv2.setNumThreads(1)
    report, records = run_experiment(args.repeats, args.seed)
    for scenario, timestamp in (("constant_irregular", 6.0), ("turn", 3.5)):
        if not cv2.imwrite(str(args.output / f"{scenario}.png"), render_trajectories(records, scenario, timestamp)):
            raise OSError("Could not save trajectory visualization.")
    with (args.output / "observations.jsonl").open("w", encoding="utf-8") as handle:
        for frame in records:
            handle.write(json.dumps(frame, allow_nan=False) + "\n")
    report["previous_implementations_and_artifacts_unchanged"] = all(
        file_sha256(Path(path)) == digest for path, digest in protected.items())
    write_json(args.output / "report.json", report)
    (args.output / "report.md").write_text(markdown_report(report), encoding="utf-8")
    if not report["previous_implementations_and_artifacts_unchanged"]:
        raise RuntimeError("A previous pipeline or experiment artifact changed.")
    print(f"Completed {report['query_frames']} synthetic query frames; results and forecasts: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
