"""Validate homography safeguards and synthetic ground truth with no camera, footage, model or download."""

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import FrozenInstanceError
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from factoryshield.calibration import (CalibrationError, FloorCalibration, box_bottom_center,
                                      transform_points)
from factoryshield.calibration_experiment import error_summary, evaluate_camera_noise, main, make_demo
from factoryshield.virtual_camera import CONTROL_POINTS_M, VALIDATION_POINTS_M, VirtualCamera


class FloorCalibrationTests(unittest.TestCase):
    """Use independent 3D pinhole projections to check metres, supported regions and fail-closed calibration."""

    def setUp(self) -> None:
        """Create an exact synthetic calibration with twelve known marks and a separate holdout grid."""
        self.camera = VirtualCamera(40)
        self.context = dict(camera_id=self.camera.camera_id, image_size=self.camera.image_size)
        self.pixels = self.camera.project_floor(CONTROL_POINTS_M)
        self.calibration = FloorCalibration.fit(self.pixels, CONTROL_POINTS_M, **self.context)

    def test_exact_heldout_metric_positions_and_forward_reprojection(self) -> None:
        """Recover independent floor positions and their image projections within numerical tolerance."""
        self.assertFalse(set(map(tuple, CONTROL_POINTS_M)) & set(map(tuple, VALIDATION_POINTS_M)))
        for truth, pixel in zip(VALIDATION_POINTS_M, self.camera.project_floor(VALIDATION_POINTS_M)):
            position = self.calibration.project_ground_contact(pixel, **self.context, plane_confirmed=True)
            np.testing.assert_allclose([position.x_m, position.y_m], truth, atol=1e-5)
            np.testing.assert_allclose(self.calibration.project_floor_point(truth, **self.context), pixel, atol=1e-4)
            self.assertEqual(position.units, "m")
            self.assertEqual(position.provenance, "synthetic_calibration")

    def test_multiple_camera_angles_recover_same_metric_point(self) -> None:
        """Different camera elevations preserve the known floor frame when calibrated separately."""
        for angle in (20, 40, 60):
            camera = VirtualCamera(angle)
            context = dict(camera_id=camera.camera_id, image_size=camera.image_size)
            calibration = FloorCalibration.fit(camera.project_floor(CONTROL_POINTS_M), CONTROL_POINTS_M, **context)
            position = calibration.project_ground_contact(camera.project_floor([[3, 14]])[0],
                                                          **context, plane_confirmed=True)
            np.testing.assert_allclose([position.x_m, position.y_m], [3, 14], atol=1e-5)

    def test_uncalibrated_mapping_never_returns_metres(self) -> None:
        """A fresh object rejects both directions and serialization instead of silently using an identity matrix."""
        calibration = FloorCalibration()
        self.assertFalse(calibration.is_calibrated)
        with self.assertRaises(CalibrationError):
            calibration.project_ground_contact([600, 400], **self.context, plane_confirmed=True)
        with self.assertRaises(CalibrationError):
            calibration.project_floor_point([6, 9], **self.context)
        with self.assertRaises(CalibrationError):
            calibration.describe()

    def test_camera_resolution_and_plane_confirmation_required(self) -> None:
        """Reject wrong cameras, resized images and unverified ground contact without changing calibration state."""
        for context in (dict(camera_id="another-camera", image_size=(1280, 720)),
                        dict(camera_id=self.camera.camera_id, image_size=(640, 360))):
            with self.assertRaises(CalibrationError):
                self.calibration.project_ground_contact([640, 360], **context, plane_confirmed=True)
        with self.assertRaises(CalibrationError):
            self.calibration.project_ground_contact([640, 360], **self.context)
        self.assertTrue(self.calibration.is_calibrated)

    def test_outside_image_and_supported_plane_are_rejected(self) -> None:
        """Do not extrapolate from a calibrated patch to arbitrary pixels or distant metric floor points."""
        for pixel in ([-1, 360], [1280, 360], [5, 5], [float("nan"), 100]):
            with self.subTest(pixel=pixel), self.assertRaises(CalibrationError):
                self.calibration.project_ground_contact(pixel, **self.context, plane_confirmed=True)
        with self.assertRaises(CalibrationError):
            self.calibration.project_floor_point([50, 50], **self.context)

    def test_calibration_boundary_is_numerically_supported(self) -> None:
        """Exact corner marks remain usable despite float32 convex-hull rounding."""
        position = self.calibration.project_ground_contact(self.pixels[0], **self.context, plane_confirmed=True)
        np.testing.assert_allclose([position.x_m, position.y_m], CONTROL_POINTS_M[0], atol=1e-5)

    def test_four_well_spread_correspondences_are_sufficient(self) -> None:
        """Support the four-point minimum without claiming those fitted points provide independent validation."""
        selected = [0, 2, 9, 11]
        calibration = FloorCalibration.fit(self.pixels[selected], CONTROL_POINTS_M[selected], **self.context)
        self.assertEqual(calibration.describe()["fit"]["inliers"], 4)

    def test_malformed_duplicate_nonfinite_and_collinear_points(self) -> None:
        """Reject insufficient, malformed, repeated or degenerate control geometry before metric mapping."""
        cases = [(self.pixels[:3], CONTROL_POINTS_M[:3]),
                 (self.pixels, CONTROL_POINTS_M[:4]),
                 (np.zeros((12, 2)), CONTROL_POINTS_M),
                 (self.pixels, np.zeros((12, 2))),
                 (np.full((12, 2), np.nan), CONTROL_POINTS_M),
                 (self.pixels, np.arange(24).reshape(12, 2)),
                 ([1, 2, 3, 4], CONTROL_POINTS_M)]
        for pixels, floor in cases:
            with self.subTest(shape=np.shape(pixels)), self.assertRaises(CalibrationError):
                FloorCalibration.fit(pixels, floor, **self.context)

    def test_bad_context_and_calibration_tolerances(self) -> None:
        """Reject unknown image geometry, absent IDs, invalid tolerances and nonfinite pixel locations."""
        for context in (dict(image_size=(0, 720), camera_id="test"),
                        dict(image_size=(1280, 720), camera_id=""),
                        dict(image_size=(1280.0, 720), camera_id="test")):
            with self.assertRaises(CalibrationError):
                FloorCalibration.fit(self.pixels, CONTROL_POINTS_M, **context)
        for extra in (dict(ransac_threshold_px=0), dict(max_rms_px=float("inf")), dict(seed=-1)):
            with self.assertRaises(CalibrationError):
                FloorCalibration.fit(self.pixels, CONTROL_POINTS_M, **self.context, **extra)
        outside = self.pixels.copy()
        outside[0] = [-1, 20]
        with self.assertRaises(CalibrationError):
            FloorCalibration.fit(outside, CONTROL_POINTS_M, **self.context)

    def test_small_pixel_support_is_rejected(self) -> None:
        """A tiny control cluster cannot authorize metre estimates over an entire warehouse image."""
        pixels = (self.pixels - self.pixels.mean(0)) * 0.001 + [640, 360]
        with self.assertRaises(CalibrationError):
            FloorCalibration.fit(pixels, CONTROL_POINTS_M, **self.context)

    def test_ransac_outliers_and_insufficient_consensus(self) -> None:
        """A few incorrect marks can be excluded, but widespread disagreement cannot become a calibration."""
        corrupted = self.pixels.copy()
        corrupted[4] += [40, -30]
        calibration = FloorCalibration.fit(corrupted, CONTROL_POINTS_M, **self.context)
        self.assertFalse(calibration.describe()["fit"]["inlier_mask"][4])
        self.assertEqual(calibration.describe()["fit"]["inliers"], 11)
        matrix = np.asarray(self.calibration.describe()["floor_to_image"])
        mask = np.array([1] * 8 + [0] * 4, np.uint8).reshape(-1, 1)
        with patch("factoryshield.calibration.cv2.findHomography", return_value=(matrix, mask)):
            with self.assertRaises(CalibrationError):
                FloorCalibration.fit(self.pixels, CONTROL_POINTS_M, **self.context)

    def test_failed_singular_and_high_residual_fits(self) -> None:
        """Reject failed OpenCV results, singular maps and excessive reprojection residuals."""
        matrix = np.asarray(self.calibration.describe()["floor_to_image"])
        translated = matrix.copy()
        translated[0] += 20 * matrix[2]
        mask = np.ones((12, 1), np.uint8)
        for result in ((None, None), (np.ones((3, 3)), mask), (translated, mask)):
            with patch("factoryshield.calibration.cv2.findHomography", return_value=result):
                with self.assertRaises(CalibrationError):
                    FloorCalibration.fit(self.pixels, CONTROL_POINTS_M, **self.context)

    def test_projective_horizon_is_rejected(self) -> None:
        """A vanishing denominator must raise an error, not return zero or an enormous metric estimate."""
        matrix = np.array([[1.0, 0, 0], [0, 1, 0], [1, 0, -5]])
        with self.assertRaises(CalibrationError):
            transform_points(matrix, np.array([[5.0, 1]]))
        with patch("factoryshield.calibration.cv2.findHomography",
                   return_value=(np.array([[1.0, 0, 0], [0, 1, 0], [0, 1, -9]]), np.ones((12, 1), np.uint8))):
            with self.assertRaises(CalibrationError):
                FloorCalibration.fit(self.pixels, CONTROL_POINTS_M, **self.context)

    def test_diagnostics_are_detached_and_positions_immutable(self) -> None:
        """Editing report matrices/masks or a returned position cannot silently mutate a trusted calibration."""
        description = self.calibration.describe()
        description["image_to_floor"][0][0] = float("nan")
        description["fit"]["inlier_mask"][0] = False
        position = self.calibration.project_ground_contact([640, 360], **self.context, plane_confirmed=True)
        self.assertTrue(self.calibration.describe()["fit"]["inlier_mask"][0])
        with self.assertRaises(FrozenInstanceError):
            position.x_m = 0
        json.dumps(self.calibration.describe(), allow_nan=False)

    def test_box_anchor_is_explicitly_an_assumption(self) -> None:
        """Bottom-center extraction validates a box but cannot bypass explicit floor-plane confirmation."""
        self.assertEqual(box_bottom_center([10, 20, 30, 50]), (20, 50))
        for box in ([1, 2, 1, 4], [1, 2, 3], [0, 0, 1, float("inf")]):
            with self.assertRaises(CalibrationError):
                box_bottom_center(box)
        with self.assertRaises(CalibrationError):
            self.calibration.project_ground_contact(box_bottom_center([620, 300, 660, 360]), **self.context)


class VirtualExperimentTests(unittest.TestCase):
    """Exercise the analytic simulator, bounded experiment, headless visualization and evidence files."""

    def test_camera_geometry_and_invalid_projections(self) -> None:
        """Check a proper world-to-camera rotation, optical center and behind-camera rejection."""
        camera = VirtualCamera(40)
        np.testing.assert_allclose(camera.rotation @ camera.rotation.T, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(camera.rotation), 1)
        np.testing.assert_allclose(camera.project_floor([[6, 9]])[0], [640, 360])
        with self.assertRaises(ValueError):
            camera.project([camera.position_m])
        with self.assertRaises(ValueError):
            camera.project([[1, 2]])
        for angle in (0, 90, float("nan")):
            with self.assertRaises(ValueError):
                VirtualCamera(angle)

    def test_noise_experiment_bounds_determinism_and_rejection_accounting(self) -> None:
        """Every request is either estimated or rejected, and repeated seeded runs have identical numerical results."""
        results, evidence = evaluate_camera_noise(trials=1, seed=42)
        repeated, _ = evaluate_camera_noise(trials=1, seed=42)
        self.assertEqual(results, repeated)
        self.assertEqual(len(results), 27)
        self.assertEqual(len(evidence), 9)
        self.assertEqual(sum(row["metric_requests"] for row in results), 4320)
        for row in results:
            accepted = row["position_error_m"]["count"]
            rejected = sum(row["point_rejections"].values()) + row["not_attempted_invalid_calibration"]
            self.assertEqual(accepted + rejected, row["metric_requests"])
            self.assertEqual(row["calibration_accepted"] + row["calibration_rejected"], 1)
            if row["calibration_noise_sigma_px"] == row["contact_noise_sigma_px"] == 0:
                self.assertEqual(accepted, 160)
                self.assertLess(row["position_error_m"]["rmse"], 1e-5)

    def test_noise_worsens_metric_error_for_the_same_fit(self) -> None:
        """Increasing contact noise degrades conditional position accuracy under an otherwise exact calibration."""
        results, _ = evaluate_camera_noise(trials=1)
        for angle in (20, 40, 60):
            rows = [row for row in results if row["elevation_degrees"] == angle
                    and row["calibration_noise_sigma_px"] == 0]
            errors = [row["position_error_m"]["rmse"] for row in rows]
            self.assertLess(errors[0], errors[1])
            self.assertLess(errors[1], errors[2])

    def test_empty_error_is_undefined_and_invalid_budgets_fail(self) -> None:
        """Undefined error statistics must not masquerade as zero error after all estimates were rejected."""
        self.assertIsNone(error_summary([])["rmse"])
        self.assertEqual(error_summary([3, 4])["rmse"], np.sqrt(12.5))
        for trials in (0, 51):
            with self.assertRaises(ValueError):
                evaluate_camera_noise(trials=trials)

    def test_demo_saves_metric_truth_and_birds_eye_images(self) -> None:
        """Render static perspective/BEV images and preserve metre-valued GT separate from noisy estimates."""
        import cv2

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            demo = make_demo(root)
            self.assertEqual(len(demo["objects"]), 4)
            self.assertEqual(cv2.imread(str(root / "perspective.png")).shape, (720, 1280, 3))
            self.assertEqual(cv2.imread(str(root / "birds_eye.png")).shape, (800, 600, 3))
            self.assertTrue(all(item["estimated_m"] is not None for item in demo["objects"]))

    def test_headless_runner_and_existing_output_protection(self) -> None:
        """Write a complete small experiment and refuse to overwrite any earlier evidence."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main(["--trials", "1", "--output", str(root)]), 0)
            report = json.loads((root / "report.json").read_text())
            self.assertTrue(report["protected_implementations_and_results_unchanged"])
            self.assertIsNone(report["real_world_calibration_metrics"])
            previous = (root / "report.json").read_bytes()
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(["--output", str(root)])
            self.assertEqual((root / "report.json").read_bytes(), previous)


if __name__ == "__main__":
    unittest.main()
