"""Reproducible synthetic camera-angle/noise validation with separate metric calibration and held-out points."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import platform

import cv2
import numpy as np

from factoryshield.artifacts import file_sha256
from factoryshield.baseline_dataset import write_json
from factoryshield.calibration import CalibrationError, FloorCalibration
from factoryshield.virtual_camera import (CONTROL_POINTS_M, FLOOR_SIZE_M, VALIDATION_POINTS_M,
                                          VirtualCamera, render_birds_eye, render_warehouse)


ANGLES_DEGREES = (20, 40, 60)
NOISE_LEVELS_PX = (0, 1, 3)


def error_summary(errors: list[float]) -> dict:
    """Describe accepted-point Euclidean errors; undefined statistics stay null rather than implying perfect accuracy."""
    if not errors:
        return dict(count=0, mean=None, median=None, rmse=None, p95=None, maximum=None)
    array = np.asarray(errors)
    return {"count": len(errors), "mean": float(np.mean(array)), "median": float(np.median(array)),
            "rmse": float(np.sqrt(np.mean(array ** 2))), "p95": float(np.percentile(array, 95)),
            "maximum": float(np.max(array))}


def evaluate_camera_noise(trials: int = 20, seed: int = 42) -> tuple[list[dict], list[dict]]:
    """Fit 12 marks and test 160 distinct floor points over fixed angles and independently generated pixel perturbations."""
    if type(trials) is not int or not 1 <= trials <= 50 or type(seed) is not int or not 0 <= seed < 2 ** 31:
        raise ValueError("Use 1..50 trials and a nonnegative 32-bit seed.")
    generator = np.random.default_rng(seed)
    results, evidence = [], []
    for angle in ANGLES_DEGREES:
        camera = VirtualCamera(angle)
        true_controls = camera.project_floor(CONTROL_POINTS_M)
        true_pixels = camera.project_floor(VALIDATION_POINTS_M)
        context = dict(camera_id=camera.camera_id, image_size=camera.image_size)
        for calibration_noise in NOISE_LEVELS_PX:
            rows = {contact_noise: {"elevation_degrees": angle, "calibration_noise_sigma_px": calibration_noise,
                                   "contact_noise_sigma_px": contact_noise, "calibration_accepted": 0,
                                   "calibration_rejected": 0, "metric_requests": trials * len(true_pixels),
                                   "calibration_rejections": Counter(), "point_rejections": Counter(),
                                   "not_attempted_invalid_calibration": 0, "errors_m": [],
                                   "heldout_forward_errors_px": [], "heldout_forward_rejected": 0}
                    for contact_noise in NOISE_LEVELS_PX}
            for trial in range(trials):
                controls = true_controls + generator.normal(0, calibration_noise, true_controls.shape)
                contact_perturbation = generator.normal(0, 1, true_pixels.shape)
                calibration = None
                trial_evidence = {"elevation_degrees": angle, "calibration_noise_sigma_px": calibration_noise,
                                  "trial": trial + 1, "observed_control_pixels": controls.tolist()}
                try:
                    calibration = FloorCalibration.fit(controls, CONTROL_POINTS_M, **context, seed=seed)
                    trial_evidence["calibration"] = calibration.describe()
                except CalibrationError as error:
                    trial_evidence["calibration_rejection"] = str(error)
                forward_errors = []
                forward_rejected = 0
                if calibration is not None:
                    for truth, true_pixel in zip(VALIDATION_POINTS_M, true_pixels):
                        try:
                            projected = calibration.project_floor_point(truth, **context)
                            forward_errors.append(float(np.linalg.norm(np.asarray(projected) - true_pixel)))
                        except CalibrationError:
                            forward_rejected += 1
                trial_evidence["contact_trials"] = []
                for contact_noise, row in rows.items():
                    if calibration is None:
                        row["calibration_rejected"] += 1
                        row["calibration_rejections"][trial_evidence["calibration_rejection"]] += 1
                        row["not_attempted_invalid_calibration"] += len(true_pixels)
                        continue
                    row["calibration_accepted"] += 1
                    row["heldout_forward_errors_px"].extend(forward_errors)
                    row["heldout_forward_rejected"] += forward_rejected
                    errors, rejected = [], Counter()
                    observed = true_pixels + contact_perturbation * contact_noise
                    for truth, pixel in zip(VALIDATION_POINTS_M, observed):
                        try:
                            position = calibration.project_ground_contact(pixel, **context, plane_confirmed=True)
                            errors.append(float(np.linalg.norm(np.array([position.x_m, position.y_m]) - truth)))
                        except CalibrationError as error:
                            rejected[str(error)] += 1
                    row["errors_m"].extend(errors)
                    row["point_rejections"].update(rejected)
                    trial_evidence["contact_trials"].append({"contact_noise_sigma_px": contact_noise,
                                                             "errors_m": errors, "rejections": dict(rejected)})
                evidence.append(trial_evidence)
            for row in rows.values():
                errors = row.pop("errors_m")
                forward = row.pop("heldout_forward_errors_px")
                row["position_error_m"] = error_summary(errors)
                row["heldout_forward_projection_error_px"] = error_summary(forward)
                row["accepted_fraction_of_all_requests"] = len(errors) / row["metric_requests"]
                row["calibration_rejections"] = dict(row["calibration_rejections"])
                row["point_rejections"] = dict(row["point_rejections"])
                results.append(row)
    return results, evidence


def make_demo(output: Path, seed: int = 42) -> dict:
    """Save one fixed-camera perspective/BEV pair using independently perturbed known object floor contacts."""
    generator = np.random.default_rng(seed)
    camera = VirtualCamera(40)
    context = dict(camera_id=camera.camera_id, image_size=camera.image_size)
    controls = camera.project_floor(CONTROL_POINTS_M) + generator.normal(0, 0.5, (len(CONTROL_POINTS_M), 2))
    calibration = FloorCalibration.fit(controls, CONTROL_POINTS_M, **context, seed=seed)
    objects = []
    for index, (label, truth) in enumerate((('person', (2, 3)), ('forklift', (4, 8)),
                                           ('person', (8, 12)), ('forklift', (10, 16))), 1):
        pixel = camera.project_floor([truth])[0] + generator.normal(0, 1, 2)
        item = {"id": f"O{index}", "label": label, "ground_truth_m": list(truth),
                "observed_pixel": pixel.tolist(), "estimated_m": None, "error_m": None}
        try:
            estimated = calibration.project_ground_contact(pixel, **context, plane_confirmed=True)
            item["estimated_m"] = [estimated.x_m, estimated.y_m]
            item["error_m"] = float(np.linalg.norm(np.asarray(item["estimated_m"]) - truth))
        except CalibrationError as error:
            item["rejection"] = str(error)
        objects.append(item)
    for name, image in (("perspective.png", render_warehouse(camera, controls, objects)),
                        ("birds_eye.png", render_birds_eye(objects))):
        if not cv2.imwrite(str(output / name), image):
            raise OSError(f"Could not write {name}.")
    return {"camera": camera.describe(), "calibration": calibration.describe(), "objects": objects,
            "calibration_noise_sigma_px": 0.5, "contact_noise_sigma_px": 1,
            "labels": "Assigned synthetic object labels, not detector or tracker outputs."}


def markdown_report(report: dict) -> str:
    """Render every angle/noise result with explicit rejection denominators and separate metre/pixel errors."""
    lines = ["# Phase 4 synthetic homography experiment", "",
             "Synthetic ground truth only; no real-camera calibration or safety validation.", "",
             "Errors below are conditional on accepted estimates. Rejected calibration requests remain in the denominator.", "",
             "| Elevation deg | Control sigma px | Contact sigma px | Fits accepted | Positions accepted | Position RMSE m | p95 m | Heldout forward RMSE px |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in report["results"]:
        metric, forward = row["position_error_m"], row["heldout_forward_projection_error_px"]
        metric_rms = f"{metric['rmse']:.6f}" if metric["rmse"] is not None else "undefined"
        metric_p95 = f"{metric['p95']:.6f}" if metric["p95"] is not None else "undefined"
        forward_rms = f"{forward['rmse']:.6f}" if forward["rmse"] is not None else "undefined"
        lines.append(f"| {row['elevation_degrees']} | {row['calibration_noise_sigma_px']} | {row['contact_noise_sigma_px']} | "
                     f"{row['calibration_accepted']}/{report['configuration']['trials']} | "
                     f"{metric['count']}/{row['metric_requests']} | {metric_rms} | {metric_p95} | {forward_rms} |")
    lines.extend(["", "Paired contact-noise levels share each fitted calibration and standardized perturbations.",
                  "Repeated points/fits are correlated; no confidence intervals or real-world error guarantees are claimed.",
                  "See report.json for per-reason rejection counts, maxima, geometry and preservation checks.", ""])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Run a bounded offline experiment in a fresh output directory while verifying prior pipeline/evidence hashes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/phase4"))
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if not 1 <= args.trials <= 50 or not 0 <= args.seed < 2 ** 31 or args.output.exists():
        parser.error("Use 1..50 trials, a nonnegative 32-bit seed and a new output directory.")
    protected_paths = [Path("src/factoryshield") / filename for filename in
                       ("video_stream.py", "detection.py", "tracking.py", "cli.py", "benchmark.py")]
    protected_paths += [path for directory in (Path("outputs/phase3"), Path("outputs/phase3_1"))
                        for path in directory.rglob("*") if path.is_file()]
    protected = {str(path): file_sha256(path) for path in protected_paths}
    args.output.mkdir(parents=True)
    configuration = {"trials": args.trials, "seed": args.seed, "floor_size_m": FLOOR_SIZE_M,
                     "camera_elevations_degrees": ANGLES_DEGREES, "control_noise_sigma_px": NOISE_LEVELS_PX,
                     "contact_noise_sigma_px": NOISE_LEVELS_PX, "control_points_m": CONTROL_POINTS_M.tolist(),
                     "heldout_floor_points_m": VALIDATION_POINTS_M.tolist(), "image_size": [1280, 720],
                     "maximum_fits": 3 * 3 * args.trials,
                     "metric_requests": 3 * 3 * 3 * args.trials * len(VALIDATION_POINTS_M),
                     "model": "Ideal pinhole, focal length 700 px, flat z=0 floor, zero distortion; no inference/tracking.",
                     "noise": "Independent zero-mean Gaussian x/y control/contact pixel errors. Contact noise levels paired within fits."}
    write_json(args.output / "plan.json", {"created_utc": datetime.now(timezone.utc).isoformat(),
               "configuration": configuration, "protected_sha256": protected})
    cv2.setNumThreads(1)
    results, evidence = evaluate_camera_noise(args.trials, args.seed)
    demo = make_demo(args.output, args.seed)
    unchanged = all(file_sha256(Path(path)) == digest for path, digest in protected.items())
    report = {"schema_version": 1, "configuration": configuration,
              "environment": {"python": platform.python_version(), "opencv": cv2.__version__, "numpy": np.__version__},
              "cameras": [VirtualCamera(angle).describe() for angle in ANGLES_DEGREES],
              "results": results, "demo": demo, "protected_implementations_and_results_unchanged": unchanged,
              "real_world_calibration_metrics": None,
              "limitations": ["Synthetic planar ideal-camera validation only; not independent real-camera testing.",
                              "Ground-contact pixels are known simulated contacts, not inferred from detector boxes.",
                              "No lens distortion, rolling shutter, camera motion, uneven floors or systematic annotation bias simulated.",
                              "Accuracy statistics exclude rejected outputs; report rejection coverage alongside error.",
                              "Different angles alter projected scale/height as well as projective conditioning.",
                              "No velocity, trajectory or collision estimation; prior detections/tracks are not assigned metres."]}
    write_json(args.output / "trials.json", evidence)
    write_json(args.output / "report.json", report)
    (args.output / "report.md").write_text(markdown_report(report), encoding="utf-8")
    if not unchanged:
        raise RuntimeError("An existing pipeline or benchmark artifact changed during the experiment.")
    print(f"Completed {len(results)} angle/noise conditions; report and visualizations: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
