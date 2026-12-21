"""Check causal calibrated motion, irregular-time fits, explicit quality states and synthetic validation without downloads."""

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from factoryshield.calibration import CalibrationError, FloorCalibration, FloorPosition
from factoryshield.motion import (HORIZONS_S, METHODS, MotionConfig, MotionEstimator,
                                 MotionObservation, calibration_key, project_observation)
from factoryshield.motion_experiment import main, render_trajectories, run_experiment
from factoryshield.motion_scenarios import SCENARIOS, is_occluded, observation_times, trajectory_state
from factoryshield.virtual_camera import CONTROL_POINTS_M, VirtualCamera


class MotionTests(unittest.TestCase):
    """Use exact metric fixtures plus a real Phase 4 projection, never detector-box centers or assumed frame timing."""

    def setUp(self) -> None:
        """Create a known virtual floor frame shared by independently instantiated per-object estimators."""
        self.camera = VirtualCamera(40)
        self.context = dict(camera_id=self.camera.camera_id, image_size=self.camera.image_size)
        self.calibration = FloorCalibration.fit(self.camera.project_floor(CONTROL_POINTS_M), CONTROL_POINTS_M, **self.context)
        self.key = calibration_key(self.calibration)

    def observation(self, timestamp: float, position=(4.0, 7.0)) -> MotionObservation:
        """Construct an exact already-calibrated metric fixture in the verified floor frame."""
        return MotionObservation(timestamp, FloorPosition(*position, self.camera.camera_id), self.key)

    def moving_estimator(self, method: str, times=(0.0, 0.1, 0.4, 0.7, 1.0), velocity=(0.4, 0.6)) -> MotionEstimator:
        """Populate a causal constant-velocity history with nonuniform time intervals."""
        estimator = MotionEstimator(self.calibration, method)
        for timestamp in times:
            estimator.add(self.observation(timestamp, (3 + velocity[0] * timestamp, 6 + velocity[1] * timestamp)))
        return estimator

    def test_pixel_adapter_uses_calibrated_contacts(self) -> None:
        """Attach capture time to Phase 4 metric output only after explicit plane/context validation."""
        pixel = self.camera.project_floor([[4, 8]])[0]
        observation = project_observation(self.calibration, 0.3, pixel, **self.context, plane_confirmed=True)
        np.testing.assert_allclose([observation.position.x_m, observation.position.y_m], [4, 8], atol=1e-5)
        self.assertEqual(observation.timestamp_s, 0.3)
        self.assertEqual(observation.calibration_id, self.key)
        with self.assertRaises(CalibrationError):
            project_observation(self.calibration, 0.3, pixel, **self.context)
        with self.assertRaises(CalibrationError):
            MotionEstimator(FloorCalibration())

    def test_constant_velocity_with_irregular_sampling(self) -> None:
        """Both methods recover exact vector velocity using seconds, not a nominal source FPS."""
        for method in METHODS:
            estimate = self.moving_estimator(method).estimate(1.0)
            self.assertTrue(estimate.reliable)
            np.testing.assert_allclose(estimate.velocity_m_s, [0.4, 0.6], atol=1e-12)
            self.assertAlmostEqual(estimate.speed_m_s, np.hypot(0.4, 0.6))
            self.assertAlmostEqual(estimate.direction_degrees, np.degrees(np.arctan2(0.6, 0.4)))

    def test_four_horizons_and_constant_velocity_endpoints(self) -> None:
        """Forecast all requested horizons from the last measured position, not an LS-smoothed hidden origin."""
        for method in METHODS:
            estimator = self.moving_estimator(method)
            predictions = estimator.predict(estimator.estimate(1.0))
            self.assertEqual(tuple(item.horizon_s for item in predictions), HORIZONS_S)
            for prediction in predictions:
                self.assertTrue(prediction.reliable)
                np.testing.assert_allclose(prediction.position_m,
                                           [3 + 0.4 * prediction.timestamp_s, 6 + 0.6 * prediction.timestamp_s], atol=1e-12)

    def test_no_history_and_warmup_are_not_zero_velocity(self) -> None:
        """Insufficient observations yield explicit null velocity/predictions rather than claiming the object is stationary."""
        estimator = MotionEstimator(self.calibration)
        empty = estimator.estimate(0)
        self.assertIsNone(empty.velocity_m_s)
        self.assertIn("no_observations", empty.reasons)
        estimator.add(self.observation(0))
        warmup = estimator.estimate(0)
        self.assertIn("insufficient_history", warmup.reasons)
        self.assertIsNone(warmup.stationary)
        self.assertTrue(all(item.position_m is None and not item.reliable for item in estimator.predict(warmup)))

    def test_stationary_direction_is_undefined(self) -> None:
        """A stationary position has zero speed and no direction; zero deadband still recognizes exact stationarity."""
        for method in METHODS:
            estimator = MotionEstimator(self.calibration, method, MotionConfig(stationary_speed_m_s=0))
            for timestamp in (0, 0.2, 0.4, 0.6):
                estimator.add(self.observation(timestamp))
            estimate = estimator.estimate(0.6)
            self.assertTrue(estimate.stationary)
            self.assertEqual(estimate.speed_m_s, 0)
            self.assertIsNone(estimate.direction_degrees)

    def test_stationary_deadband_is_explicit(self) -> None:
        """Motion below the configured threshold is deliberately suppressed, while raw slope remains inspectable."""
        estimator = self.moving_estimator("finite_difference", velocity=(0.02, 0))
        estimate = estimator.estimate(1)
        self.assertTrue(estimate.stationary)
        self.assertEqual(estimate.velocity_m_s, (0, 0))
        self.assertAlmostEqual(estimate.raw_velocity_m_s[0], 0.02)

    def test_direction_uses_world_axes_and_wraps(self) -> None:
        """Direction is counterclockwise from positive world x, expressed in [0,360) degrees."""
        estimator = self.moving_estimator("finite_difference", velocity=(0, -0.4))
        self.assertAlmostEqual(estimator.estimate(1).direction_degrees, 270)

    def test_short_occlusion_is_tentative_and_uses_query_time(self) -> None:
        """Coast through a short gap, accounting for observation age before adding each requested horizon."""
        estimator = self.moving_estimator("least_squares")
        original = estimator.observations
        estimate = estimator.estimate(1.2)
        self.assertFalse(estimate.reliable)
        self.assertIn("occluded_coasting", estimate.reasons)
        predictions = estimator.predict(estimate)
        self.assertFalse(predictions[0].reliable)
        np.testing.assert_allclose(predictions[0].position_m, [3 + 0.4 * 1.7, 6 + 0.6 * 1.7], atol=1e-12)
        self.assertEqual(estimator.observations, original)

    def test_stale_observations_suppress_predictions(self) -> None:
        """After maximum coasting age, no old velocity may be repackaged as a valid fresh forecast."""
        estimator = self.moving_estimator("finite_difference")
        estimate = estimator.estimate(1.6)
        self.assertIsNone(estimate.velocity_m_s)
        self.assertIn("stale_observations", estimate.reasons)
        self.assertTrue(all(item.position_m is None for item in estimator.predict(estimate)))

    def test_long_gap_reappearance_resets_segment_and_warmup(self) -> None:
        """Do not connect velocity across a long occlusion even if an upstream tracker reuses its ID."""
        estimator = self.moving_estimator("least_squares")
        estimator.add(self.observation(2.0))
        estimate = estimator.estimate(2.0)
        self.assertEqual(estimate.segment_id, 1)
        self.assertEqual(estimate.sample_count, 1)
        self.assertIsNone(estimate.velocity_m_s)

    def test_short_gap_reappearance_preserves_true_time_baseline(self) -> None:
        """A recovered measurement inside the retention gap can reuse history without invented intermediate samples."""
        estimator = self.moving_estimator("finite_difference")
        estimator.add(self.observation(1.4, [3 + 0.4 * 1.4, 6 + 0.6 * 1.4]))
        estimate = estimator.estimate(1.4)
        self.assertEqual(estimate.segment_id, 0)
        np.testing.assert_allclose(estimate.velocity_m_s, [0.4, 0.6], atol=1e-12)

    def test_duplicate_backward_and_future_query_rejected(self) -> None:
        """Out-of-order timestamps fail before corrupting history, and queries cannot consume future observations."""
        estimator = self.moving_estimator("least_squares")
        original = estimator.observations
        for timestamp in (1.0, 0.9):
            with self.assertRaises(ValueError):
                estimator.add(self.observation(timestamp))
        with self.assertRaises(ValueError):
            estimator.estimate(0.8)
        self.assertEqual(estimator.observations, original)

    def test_nonfinite_unmetric_and_wrong_calibration_positions_rejected(self) -> None:
        """Pixel/centimetre coordinates, NaNs and changed calibration identities cannot enter metre histories."""
        for position in (FloorPosition(float("nan"), 5, self.camera.camera_id),
                         FloorPosition(4, 5, self.camera.camera_id, units="cm")):
            with self.assertRaises(ValueError):
                MotionObservation(0, position, self.key)
        for timestamp in (float("nan"), float("inf"), -1):
            with self.assertRaises(ValueError):
                self.observation(timestamp)
        estimator = MotionEstimator(self.calibration)
        with self.assertRaises(ValueError):
            estimator.add(replace(self.observation(0), calibration_id="another-calibration"))
        with self.assertRaises(ValueError):
            estimator.add(self.observation(0, [50, 50]))

    def test_method_and_calibration_prediction_context(self) -> None:
        """Prediction cannot silently reinterpret another calibration/method's estimate."""
        estimator = self.moving_estimator("finite_difference")
        estimate = estimator.estimate(1)
        for bad in (replace(estimate, calibration_id="other"), replace(estimate, method="least_squares")):
            with self.assertRaises(ValueError):
                estimator.predict(bad)

    def test_minimum_dt_and_ls_span_guards(self) -> None:
        """Reject near-coincident finite differences and too-short LS fits, with stable floating-point boundaries."""
        estimator = MotionEstimator(self.calibration, "finite_difference")
        estimator.add(self.observation(0.28))
        estimator.add(self.observation(0.3, [4.01, 7]))
        self.assertTrue(estimator.estimate(0.3).reliable)
        estimator.add(self.observation(0.301, [4.02, 7]))
        self.assertIn("time_baseline_too_short", estimator.estimate(0.301).reasons)
        estimator = MotionEstimator(self.calibration)
        for timestamp in (0, 0.05, 0.1):
            estimator.add(self.observation(timestamp))
        self.assertIn("time_baseline_too_short", estimator.estimate(0.1).reasons)

    def test_large_absolute_timestamps_remain_numerically_stable(self) -> None:
        """LS subtracts the last timestamp before fitting, avoiding a poorly scaled epoch-time intercept."""
        estimator = MotionEstimator(self.calibration)
        for elapsed in (0, 0.2, 0.4, 0.6, 0.8):
            estimator.add(self.observation(1_000_000_000 + elapsed, [4 + elapsed * 0.5, 7]))
        estimate = estimator.estimate(1_000_000_000.8)
        self.assertAlmostEqual(estimate.velocity_m_s[0], 0.5, places=6)

    def test_implausible_speed_and_poor_ls_fit_are_unavailable(self) -> None:
        """Large jumps and nonlinear/noisy windows are flagged without exporting diagnostic raw slopes as valid velocities."""
        estimator = MotionEstimator(self.calibration, "finite_difference")
        estimator.add(self.observation(0, [3, 6]))
        estimator.add(self.observation(0.1, [5, 6]))
        self.assertIn("implausible_speed", estimator.estimate(0.1).reasons)
        self.assertIsNone(estimator.estimate(0.1).velocity_m_s)
        estimator = MotionEstimator(self.calibration)
        for index in range(11):
            estimator.add(self.observation(index / 10, [4 + (-1) ** index * 0.5, 7]))
        self.assertIn("nonlinear_or_noisy_fit", estimator.estimate(1).reasons)
        self.assertIsNone(estimator.estimate(1).velocity_m_s)

    def test_bounded_history_and_explicit_reset(self) -> None:
        """Bound both sample count and elapsed history; resetting does not retain a previous object's slope."""
        estimator = MotionEstimator(self.calibration, config=MotionConfig(max_points=5))
        for index in range(21):
            estimator.add(self.observation(index / 10))
        self.assertEqual(len(estimator.observations), 5)
        self.assertGreaterEqual(estimator.observations[0].timestamp_s, 1)
        estimator.reset()
        self.assertEqual(estimator.observations, ())
        self.assertIsNone(estimator.estimate(2).velocity_m_s)

    def test_prediction_outside_support_is_explicitly_unavailable(self) -> None:
        """Do not clip or certify a forecast that leaves the calibrated floor patch."""
        estimator = MotionEstimator(self.calibration, "finite_difference")
        estimator.add(self.observation(0, [9.9, 9]))
        estimator.add(self.observation(0.1, [10, 9]))
        predictions = estimator.predict(estimator.estimate(0.1))
        self.assertIsNotNone(predictions[0].position_m)
        self.assertIsNone(predictions[-1].position_m)
        self.assertIn("outside_calibrated_region", predictions[-1].reasons)

    def test_object_histories_do_not_share_state(self) -> None:
        """Independent estimator instances cannot let one object's stationary history alter another's velocity."""
        moving = self.moving_estimator("least_squares")
        stationary = MotionEstimator(self.calibration)
        for timestamp in (0, 0.3, 0.6):
            stationary.add(self.observation(timestamp))
        self.assertTrue(stationary.estimate(0.6).stationary)
        np.testing.assert_allclose(moving.estimate(1).velocity_m_s, [0.4, 0.6], atol=1e-12)

    def test_invalid_motion_settings(self) -> None:
        """Reject unbounded/inconsistent windows, impossible gates and unknown algorithms."""
        for extra in (dict(window_s=0), dict(max_points=2), dict(max_coast_s=2),
                      dict(minimum_dt_s=float("nan")), dict(stationary_speed_m_s=9)):
            with self.assertRaises(ValueError):
                MotionConfig(**extra)
        with self.assertRaises(ValueError):
            MotionEstimator(self.calibration, "unknown")


class MotionExperimentTests(unittest.TestCase):
    """Validate analytic future GT, fair paired scoring, deterministic simulation and headless evidence generation."""

    def test_analytic_states_and_occlusions(self) -> None:
        """Ground truth covers constant/accelerating/stationary/turning/stopping paths and both occlusion lengths."""
        self.assertEqual(trajectory_state("turn", 5), ((4.4, 5.6), (0.0, 0.6)))
        self.assertEqual(trajectory_state("stop_start", 4)[1], (0, 0))
        self.assertTrue(is_occluded("occlusion_irregular", 2.1))
        self.assertTrue(is_occluded("occlusion_irregular", 4.8))
        self.assertFalse(is_occluded("occlusion_irregular", 5.3))
        times = observation_times("constant_irregular")
        self.assertTrue(np.all(np.diff(times) > 0))
        self.assertGreater(float(np.std(np.diff(times))), 0.01)
        self.assertLessEqual(times[-1], 8)
        for name in SCENARIOS:
            self.assertTrue(np.isfinite(trajectory_state(name, 11)).all())

    def test_comparison_coverage_determinism_and_visualization(self) -> None:
        """Both methods share measurements and common-score denominators; all outputs are accounted for and serializable."""
        report, records = run_experiment(repeats=1)
        repeated, _ = run_experiment(repeats=1)
        self.assertEqual(report, repeated)
        self.assertEqual(len(report["results"]), 28)
        for row in report["results"]:
            self.assertEqual(row["queries"], row["reliable_velocity_count"] + row["tentative_velocity_count"] + row["unavailable_velocity_count"])
            for prediction in row["predictions"].values():
                self.assertEqual(row["queries"], prediction["reliable_count"] + prediction["tentative_count"] + prediction["unavailable_count"])
        for scenario in SCENARIOS:
            rows = [row for row in report["results"] if row["scenario"] == scenario and row["pixel_noise_sigma"] == 1]
            self.assertEqual(rows[0]["common_reliable_velocity_error_m_s"]["count"], rows[1]["common_reliable_velocity_error_m_s"]["count"])
        image = render_trajectories(records, "turn", 3.5)
        self.assertEqual(image.shape, (840, 1200, 3))
        json.dumps(report, allow_nan=False)

    def test_headless_runner_and_output_protection(self) -> None:
        """Generate results/trajectory images without a GUI or downloads, and refuse existing output directories."""
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main(["--repeats", "1", "--output", str(output)]), 0)
            report = json.loads((output / "report.json").read_text())
            self.assertTrue(report["previous_implementations_and_artifacts_unchanged"])
            self.assertIsNone(report["real_world_motion_metrics"])
            self.assertTrue((output / "constant_irregular.png").is_file())
            previous = (output / "report.json").read_bytes()
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(["--output", str(output)])
            self.assertEqual((output / "report.json").read_bytes(), previous)


if __name__ == "__main__":
    unittest.main()
