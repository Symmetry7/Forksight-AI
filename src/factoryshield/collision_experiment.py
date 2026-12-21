"""Bounded synthetic risk validation with an independent dense-time oracle, not a physical safety benchmark."""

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
from factoryshield.collision_risk import CollisionRiskEngine, RiskConfig, RiskObject
from factoryshield.collision_scenarios import SCENARIOS, TRUE_RADII_M, oracle_contact_time, pedestrian_missing, scenario_state
from factoryshield.motion import MotionEstimate, MotionEstimator, calibration_key, project_observation
from factoryshield.virtual_camera import CONTROL_POINTS_M, VirtualCamera


def exact_motion(position, velocity, timestamp_s: float, frame_key: str) -> MotionEstimate:
    """Build explicitly ideal current-kinematics input for mathematics validation, not a fabricated detector output."""
    speed = math.hypot(*velocity)
    direction = math.degrees(math.atan2(velocity[1], velocity[0])) % 360 if speed else None
    return MotionEstimate("synthetic_exact_kinematics", frame_key, timestamp_s, timestamp_s, tuple(position),
                          tuple(velocity), tuple(velocity), speed, direction, speed == 0, True, (), 0,
                          2, 0.1, 0, 0)


def score_sequence(records: list[dict], actual_contact_s: float | None) -> dict:
    """Score prospective warnings without inflating performance with easy post-contact frames; UNKNOWN is never a true negative."""
    eligible = [row for row in records if actual_contact_s is None or row["timestamp_s"] <= actual_contact_s + 1e-9]
    counts = dict(true_positive_frames=0, false_alarm_frames=0, missed_conflict_frames=0,
                  high_false_alarm_frames=0, low_during_conflict_frames=0, unknown_frames=0,
                  unknown_during_conflict_frames=0, low_without_conflict_frames=0)
    warnings = []
    for row in eligible:
        level, truth = row["risk"]["level"], row["gt_contact_within_horizon"]
        warning = level in ("HIGH", "CAUTION")
        counts["true_positive_frames"] += int(truth and warning)
        counts["false_alarm_frames"] += int(not truth and warning)
        counts["missed_conflict_frames"] += int(truth and not warning)
        counts["high_false_alarm_frames"] += int(not truth and level == "HIGH")
        counts["low_during_conflict_frames"] += int(truth and level == "LOW")
        counts["unknown_frames"] += int(level == "UNKNOWN")
        counts["unknown_during_conflict_frames"] += int(truth and level == "UNKNOWN")
        counts["low_without_conflict_frames"] += int(not truth and level == "LOW")
    for row in records:
        if row["risk"]["level"] in ("HIGH", "CAUTION"):
            warnings.append(row["timestamp_s"])
    first_warning = min(warnings) if warnings else None
    true_warnings = [row["timestamp_s"] for row in eligible if row["gt_contact_within_horizon"]
                     and row["risk"]["level"] in ("HIGH", "CAUTION")]
    first_true_warning = min(true_warnings) if true_warnings else None
    missed_event = actual_contact_s is not None and first_true_warning is None
    last_level = eligible[-1]["risk"]["level"] if actual_contact_s is not None and eligible else None
    return {**counts, "scored_frames": len(eligible), "actual_first_contact_s": actual_contact_s,
            "preexisting_contact": actual_contact_s == 0, "first_warning_s": first_warning,
            "first_true_positive_warning_s": first_true_warning,
            "missed_event": missed_event,
            "warning_lead_time_s": actual_contact_s - first_true_warning if actual_contact_s is not None and first_true_warning is not None else None,
            "any_warning_lead_time_s": actual_contact_s - first_warning if actual_contact_s is not None and first_warning is not None else None,
            "last_precontact_risk_level": last_level,
            "no_warning_at_last_precontact_query": actual_contact_s is not None and last_level not in ("HIGH", "CAUTION"),
            "false_alarm_sequence": actual_contact_s is None and first_warning is not None,
            "post_contact_frames_excluded": len(records) - len(eligible)}


def aggregate_scores(sequences: list[dict]) -> dict:
    """Pool event/frame diagnostics while keeping abstention, true LOW misses and conditional warning lead time distinct."""
    count_keys = ("true_positive_frames", "false_alarm_frames", "missed_conflict_frames", "high_false_alarm_frames",
                  "low_during_conflict_frames", "unknown_frames", "unknown_during_conflict_frames", "low_without_conflict_frames",
                  "scored_frames", "post_contact_frames_excluded")
    scores = [item["metrics"] for item in sequences]
    totals = {key: sum(score[key] for score in scores) for key in count_keys}
    positive = totals["true_positive_frames"]
    totals.update({"precision": positive / (positive + totals["false_alarm_frames"]) if positive + totals["false_alarm_frames"] else None,
                   "recall_including_unknown_as_missed": positive / (positive + totals["missed_conflict_frames"]) if positive + totals["missed_conflict_frames"] else None,
                   "contact_events": sum(score["actual_first_contact_s"] is not None for score in scores),
                   "missed_events": sum(score["missed_event"] for score in scores),
                   "preexisting_contact_events": sum(score["preexisting_contact"] for score in scores),
                   "no_warning_at_last_precontact_query": sum(score["no_warning_at_last_precontact_query"] for score in scores),
                   "false_alarm_sequences": sum(score["false_alarm_sequence"] for score in scores),
                   "warning_lead_time_s": error_summary([score["warning_lead_time_s"] for score in scores if score["warning_lead_time_s"] is not None])})
    return totals


def run_experiment(repeats: int = 10, seed: int = 42, config: RiskConfig | None = None) -> tuple[dict, list[dict]]:
    """Compare ideal kinematics and calibrated noisy LS motion against independently sampled GT contacts on eleven paths."""
    if not 1 <= repeats <= 20 or not 0 <= seed < 2 ** 31:
        raise ValueError("Use 1..20 repeats and a nonnegative 32-bit seed.")
    config = config or RiskConfig()
    camera = VirtualCamera(40)
    context = dict(camera_id=camera.camera_id, image_size=camera.image_size)
    calibration = FloorCalibration.fit(camera.project_floor(CONTROL_POINTS_M), CONTROL_POINTS_M, **context, seed=seed)
    engine = CollisionRiskEngine(calibration, config)
    frame_key = calibration_key(calibration)
    times = [index / 10 for index in range(61)]
    ground_truth = {name: {"first_contact_s": oracle_contact_time(name, 0, 6),
                          "future_contacts": [oracle_contact_time(name, timestamp, timestamp + config.horizon_s) for timestamp in times]}
                    for name in SCENARIOS}
    sequences, all_records = [], []
    for scenario_index, name in enumerate(SCENARIOS):
        for mode in ("exact_kinematics", "calibrated_noisy_motion"):
            for repeat in range(1 if mode == "exact_kinematics" else repeats):
                generator = np.random.default_rng(seed + scenario_index * 1000 + repeat)
                estimators = {label: MotionEstimator(calibration) for label in ("forklift", "pedestrian")}
                records, bound_checks, bound_failures = [], 0, 0
                for index, timestamp in enumerate(times):
                    true_states = scenario_state(name, timestamp)
                    objects, observed = [], {}
                    for label, (position, velocity) in zip(("forklift", "pedestrian"), true_states):
                        missing = label == "pedestrian" and pedestrian_missing(name, timestamp)
                        if mode == "exact_kinematics":
                            motion = None if missing else exact_motion(position, velocity, timestamp, frame_key)
                            position_bound, velocity_bound = 0.0, 0.0
                        else:
                            if not missing:
                                pixel = camera.project_floor([position])[0] + generator.normal(0, 1, 2)
                                try:
                                    observation = project_observation(calibration, timestamp, pixel, **context, plane_confirmed=True)
                                    estimators[label].add(observation)
                                    observed[label] = [observation.position.x_m, observation.position.y_m]
                                except CalibrationError:
                                    pass
                            motion = estimators[label].estimate(timestamp)
                            position_bound, velocity_bound = 0.1, 0.1
                            if motion.reliable:
                                bound_checks += 1
                                bound_failures += int(math.dist(motion.observed_position_m, position) > position_bound
                                                      or math.dist(motion.velocity_m_s, velocity) > velocity_bound)
                        objects.append(RiskObject(label + "_1", label, motion, position_bound, velocity_bound))
                    risk = engine.evaluate(*objects, timestamp)
                    contact = ground_truth[name]["future_contacts"][index]
                    records.append({"scenario": name, "mode": mode, "repeat": repeat + 1, "timestamp_s": timestamp,
                                    "true_states": true_states, "observed_positions_m": observed,
                                    "objects": [asdict(item) for item in objects], "risk": asdict(risk),
                                    "gt_first_contact_s": ground_truth[name]["first_contact_s"],
                                    "gt_contact_within_horizon": contact is not None,
                                    "gt_future_contact_timestamp_s": contact})
                sequences.append({"scenario": name, "mode": mode, "repeat": repeat + 1,
                                  "metrics": score_sequence(records, ground_truth[name]["first_contact_s"]),
                                  "input_uncertainty_checks": bound_checks, "input_uncertainty_bound_failures": bound_failures,
                                  "risk_level_counts_all_frames": dict(Counter(row["risk"]["level"] for row in records))})
                all_records.extend(records)
    summary = {mode: aggregate_scores([item for item in sequences if item["mode"] == mode])
               for mode in ("exact_kinematics", "calibrated_noisy_motion")}
    prospective = {mode: aggregate_scores([item for item in sequences if item["mode"] == mode and not item["metrics"]["preexisting_contact"]])
                   for mode in summary}
    report = {"schema_version": 1, "configuration": {"repeats": repeats, "seed": seed, "risk": asdict(config),
               "true_simulation_radii_m": TRUE_RADII_M, "oracle_step_s": 0.002,
               "calibrated_mode_pixel_noise_sigma": 1, "input_position_bound_m": 0.1, "input_velocity_bound_m_s": 0.1,
               "observation_duration_s": 6, "scenarios": SCENARIOS},
              "camera": camera.describe(), "calibration": calibration.describe(), "summary": summary,
              "prospective_events_only": prospective, "sequences": sequences, "pair_queries": len(all_records),
              "real_world_collision_metrics": None,
              "limitations": ["Synthetic circles/known IDs, not independent real footage or measured physical footprints.",
                              "Independent oracle uses dense GT sampling/bisection, not the risk engine TTC/TCA routines; isolated tangencies can evade sampling.",
                              "CAUTION is a proximity policy, so true near misses count as false alarms against physical-contact GT.",
                              "Unknown predictions count as missed conflict frames, never true negatives. Initial overlaps are reported separately.",
                              "Input error bounds are illustrative, not calibrated coverage; violations and nonlinear future manoeuvres are reported.",
                              "LOW is finite-horizon model output, not safe scene certification. No notifications, braking or physical control."]}
    return report, all_records


def render_conflict(records: list[dict], scenario: str, timestamp_s: float, config: RiskConfig) -> np.ndarray:
    """Visualize nominal paths, circular footprints and a labelled possible-conflict midpoint, never an asserted impact point."""
    row = next(item for item in records if item["scenario"] == scenario and item["mode"] == "calibrated_noisy_motion"
               and item["repeat"] == 1 and abs(item["timestamp_s"] - timestamp_s) < 1e-8)
    canvas = np.full((800, 850, 3), (30, 35, 40), np.uint8)

    def pixel(point) -> tuple[int, int]:
        """Map floor metres to display pixels only, leaving risk geometry in double-precision metres."""
        return round(85 + point[0] * 35), round(720 - point[1] * 35)

    for horizontal in range(13):
        cv2.line(canvas, pixel((horizontal, 0)), pixel((horizontal, 18)), (70, 70, 70), 1)
    for vertical in range(19):
        cv2.line(canvas, pixel((0, vertical)), pixel((12, vertical)), (70, 70, 70), 1)
    for item, color, radius in zip(row["objects"], ((70, 180, 245), (90, 230, 90)),
                                   (config.forklift_radius_m, config.pedestrian_radius_m)):
        motion = item["motion"]
        if motion is None or motion["observed_position_m"] is None:
            continue
        position = np.asarray(motion["observed_position_m"])
        cv2.circle(canvas, pixel(position), round(radius * 35), color, 2)
        cv2.circle(canvas, pixel(position), 4, color, -1)
        cv2.putText(canvas, item["label"], (pixel(position)[0] + 8, pixel(position)[1] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        if motion["velocity_m_s"] is not None:
            endpoint = position + np.asarray(motion["velocity_m_s"]) * config.horizon_s
            cv2.line(canvas, pixel(position), pixel(endpoint), color, 1, cv2.LINE_AA)
    risk = row["risk"]
    midpoint = risk["predicted_conflict_midpoint_m"]
    if midpoint is not None:
        cv2.drawMarker(canvas, pixel(midpoint), (70, 70, 255), cv2.MARKER_TILTED_CROSS, 20, 2)
        cv2.putText(canvas, "possible-contact midpoint", (pixel(midpoint)[0] + 10, pixel(midpoint)[1] + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 100, 255), 1)
    color = (70, 70, 255) if risk["level"] == "HIGH" else (50, 210, 245)
    cv2.putText(canvas, f"SYNTHETIC EXPERIMENT | {scenario} t={timestamp_s:g}s | {risk['level']}",
                (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 1)
    cv2.putText(canvas, "x/y metres | grid 1m | circles: configured bodies | lines: nominal CV paths",
                (20, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1)
    for index, (name, value) in enumerate((("TCA s", risk["tca_s"]), ("nominal TTC s", risk["ttc_s"]),
                                          ("possible TTC s", risk["uncertainty_ttc_s"]),
                                          ("nominal clearance m", risk["nominal_clearance_m"]),
                                          ("bounded clearance m", risk["uncertainty_adjusted_clearance_m"]))):
        text = f"{name}: {value:.3f}" if value is not None else f"{name}: unavailable / no contact"
        cv2.putText(canvas, text, (530, 140 + 30 * index), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (245, 245, 245), 1)
    cv2.putText(canvas, "Midpoint is not a physical impact point. Experimental, not a safety decision.",
                (20, 765), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)
    cv2.putText(canvas, "No braking, vehicle control or automatic notifications.", (20, 790), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1)
    return canvas


def markdown_report(report: dict) -> str:
    """Report event misses, near-miss false warnings and explicit abstentions alongside conditional lead times."""
    lines = ["# Phase 6 experimental synthetic risk", "", "Physical contact GT; HIGH/CAUTION are offline warning labels, not emitted alerts.", "",
             "Post-contact frames excluded from primary scoring. UNKNOWN counts as missed on conflict frames, never as safe.", "",
             "| Mode | Contact events | Missed events | Missed conflict frames | LOW conflict frames | UNKNOWN conflict frames | False alarm frames | HIGH false frames | Mean lead s |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for mode, metrics in report["summary"].items():
        lead = metrics["warning_lead_time_s"]["mean"]
        lead_text = f"{lead:.3f}" if lead is not None else "unavailable"
        lines.append(f"| {mode} | {metrics['contact_events']} | {metrics['missed_events']} | {metrics['missed_conflict_frames']} | "
                     f"{metrics['low_during_conflict_frames']} | {metrics['unknown_during_conflict_frames']} | "
                     f"{metrics['false_alarm_frames']} | {metrics['high_false_alarm_frames']} | {lead_text} |")
    lines.extend(["", "| Mode / scenario | Actual contact s | First true-positive warning s | Last precontact level | Missed before contact | False-warning sequence |",
                  "|---|---:|---:|---|---|---|"])
    for item in report["sequences"]:
        if item["repeat"] == 1:
            metrics = item["metrics"]
            lines.append(f"| {item['mode']} / {item['scenario']} | {metrics['actual_first_contact_s']} | {metrics['first_true_positive_warning_s']} | "
                         f"{metrics['last_precontact_risk_level']} | {metrics['missed_event']} | {metrics['false_alarm_sequence']} |")
    lines.extend(["", "Preexisting overlaps, prospective-only aggregates, all repeat details, input-bound violations and lead-time coverage are in report.json.", ""])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Run a new-directory offline experiment, with configurable JSON thresholds and protected previous sources/evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/phase6"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.output.exists() or not 1 <= args.repeats <= 20 or not 0 <= args.seed < 2 ** 31:
        parser.error("Use a NEW output directory, 1..20 repeats and a nonnegative 32-bit seed.")
    try:
        config = RiskConfig(**json.loads(args.config.read_text())) if args.config else RiskConfig()
    except (ValueError, TypeError, OSError) as error:
        parser.error(f"Invalid experimental config: {error}")
    protected_paths = [path for path in Path("src/factoryshield").glob("*.py")
                       if path.name not in ("collision_risk.py", "collision_scenarios.py", "collision_experiment.py")]
    protected_paths += [path for name in ("phase3", "phase3_1", "phase4", "phase5", "phase5_final")
                        for path in (Path("outputs") / name).rglob("*") if path.is_file()]
    protected = {str(path): file_sha256(path) for path in protected_paths}
    args.output.mkdir(parents=True)
    write_json(args.output / "plan.json", {"created_utc": datetime.now(timezone.utc).isoformat(), "repeats": args.repeats,
               "seed": args.seed, "config": asdict(config), "scenarios": SCENARIOS, "protected_sha256": protected,
               "scope": "Eleven synthetic scenarios, one exact run and up to twenty noisy-motion repeats; independent dense-time GT; no training/control."})
    cv2.setNumThreads(1)
    report, records = run_experiment(args.repeats, args.seed, config)
    for scenario, timestamp in (("crossing", 2.0), ("close_near_miss", 4.0)):
        if not cv2.imwrite(str(args.output / f"{scenario}.png"), render_conflict(records, scenario, timestamp, config)):
            raise OSError("Could not save risk visualization.")
    with (args.output / "pairs.jsonl").open("w", encoding="utf-8") as handle:
        for row in records:
            handle.write(json.dumps(row, allow_nan=False) + "\n")
    report["previous_modules_and_artifacts_unchanged"] = all(file_sha256(Path(path)) == digest for path, digest in protected.items())
    write_json(args.output / "report.json", report)
    (args.output / "report.md").write_text(markdown_report(report), encoding="utf-8")
    if not report["previous_modules_and_artifacts_unchanged"]:
        raise RuntimeError("A previous module or experiment artifact changed.")
    print(f"Completed {report['pair_queries']} synthetic pair queries: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
