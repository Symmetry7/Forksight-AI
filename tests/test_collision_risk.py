"""Independent arithmetic, fail-closed input cases and synthetic oracle validation without models or physical control."""

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict, replace
import io
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from factoryshield.calibration import FloorCalibration
from factoryshield.collision_experiment import (aggregate_scores, exact_motion, main, markdown_report,
                                              render_conflict, run_experiment, score_sequence)
from factoryshield.collision_risk import (CollisionRiskEngine, RiskConfig, RiskObject, closest_approach,
                                         first_contact_time, minimum_clearance)
from factoryshield.collision_scenarios import oracle_contact_time
from factoryshield.motion import calibration_key
from factoryshield.virtual_camera import CONTROL_POINTS_M, VirtualCamera


class CollisionMathTests(unittest.TestCase):
    """Check exact known answers and compare the growing-envelope minimum to independent dense-time sampling."""

    def test_tca_clipped_crossing_diverging_and_parallel(self) -> None:
        """TCA distinguishes a past closest approach, horizon endpoint and undefined equal-relative-velocity time."""
        raw, bounded, distance = closest_approach([3, 3], [-1, -1], 5)
        self.assertAlmostEqual(raw, 3)
        self.assertAlmostEqual(bounded, 3)
        self.assertAlmostEqual(distance, 0)
        self.assertEqual(closest_approach([5, 0], [1, 0], 3), (-5, 0, 5))
        self.assertEqual(closest_approach([5, 0], [0, 0], 3), (None, 0, 5))
        self.assertEqual(closest_approach([5, 0], [-1, 0], 3), (5, 3, 2))

    def test_circle_ttc_approach_overlap_diverge_and_horizon(self) -> None:
        """Hand-computed disc entry occurs before center coincidence, with overlap at zero and no fabricated infinite TTC."""
        self.assertAlmostEqual(first_contact_time([5, 0], [-1, 0], 1, 10), 4)
        self.assertEqual(first_contact_time([0.5, 0], [1, 0], 1, 3), 0)
        self.assertIsNone(first_contact_time([5, 0], [1, 0], 1, 10))
        self.assertIsNone(first_contact_time([5, 0], [0, 0], 1, 10))
        self.assertIsNone(first_contact_time([5, 0], [-1, 0], 1, 3))
        self.assertAlmostEqual(first_contact_time([4, 0], [-1, 0], 1, 3), 3)

    def test_tangent_and_near_miss_are_distinct(self) -> None:
        """Exact tangency counts as contact; a geometrically separated path does not."""
        self.assertAlmostEqual(first_contact_time([3, 1], [-1, 0], 1, 5), 3)
        self.assertIsNone(first_contact_time([3, 1.1], [-1, 0], 1, 5))

    def test_growing_uncertainty_quadratic_and_linear_cases(self) -> None:
        """A growing envelope can contact stationary targets; equal relative speed/growth produces a linear equation."""
        self.assertAlmostEqual(first_contact_time([2, 0], [0, 0], 1, 3, 0.5), 2)
        self.assertAlmostEqual(first_contact_time([5, 0], [-1, 0], 1, 4, 1), 2)
        self.assertLess(first_contact_time([5, 0], [-1, 0], 1, 5, 0.2), 4)

    def test_uncertainty_minimum_matches_dense_independent_sampling(self) -> None:
        """Closed-form envelope clearance agrees with direct time-grid evaluation, including growth faster than motion."""
        generator = np.random.default_rng(9)
        times = np.linspace(0, 3, 20001)
        for _ in range(30):
            relative, velocity = generator.normal(0, 3, 2), generator.normal(0, 1, 2)
            growth = float(generator.uniform(0, 2))
            timestamp, clearance = minimum_clearance(relative, velocity, 1.35, growth, 3)
            dense = np.linalg.norm(relative[None, :] + times[:, None] * velocity, axis=1) - 1.35 - growth * times
            self.assertGreaterEqual(timestamp, 0)
            self.assertLessEqual(timestamp, 3)
            self.assertAlmostEqual(clearance, float(np.min(dense)), delta=0.0002)

    def test_invalid_mathematical_inputs_rejected(self) -> None:
        """Malformed vectors and negative/nonfinite horizons or radii cannot become valid risk geometry."""
        for vector in ([1, 2, 3], [float("nan"), 1]):
            with self.assertRaises(ValueError):
                closest_approach(vector, [1, 0], 3)
        for extra in ((0, 3, 0), (1, -1, 0), (1, 3, -1)):
            with self.assertRaises(ValueError):
                first_contact_time([2, 0], [1, 0], *extra)


class CollisionEngineTests(unittest.TestCase):
    """Validate calibrated object-pair input contracts, uncertainty, classification and aggregate UNKNOWN behaviour."""

    def setUp(self) -> None:
        """Bind an exact virtual floor without modifying any previous calibration/motion implementation."""
        camera = VirtualCamera(40)
        self.calibration = FloorCalibration.fit(camera.project_floor(CONTROL_POINTS_M), CONTROL_POINTS_M,
                                                image_size=camera.image_size, camera_id=camera.camera_id)
        self.key = calibration_key(self.calibration)
        self.engine = CollisionRiskEngine(self.calibration)

    def object(self, label: str, position, velocity=(0, 0), timestamp=0.0, bounds=(0.0, 0.0)) -> RiskObject:
        """Construct explicitly ideal current kinematics for unit arithmetic, not detector/tracker claims."""
        return RiskObject(label + "_1", label, exact_motion(position, velocity, timestamp, self.key), *bounds)

    def test_high_caution_low_and_experimental_contact_midpoint(self) -> None:
        """Classify soon-contact, later-contact and separated pairs; return a labelled midpoint rather than claiming impact geometry."""
        forklift = self.object("forklift", [3, 8], [0.5, 0])
        high = self.engine.evaluate(forklift, self.object("pedestrian", [5, 8], [-0.5, 0]), 0)
        self.assertEqual(high.level, "HIGH")
        self.assertAlmostEqual(high.ttc_s, 0.65)
        self.assertIsNotNone(high.predicted_conflict_midpoint_m)
        caution = self.engine.evaluate(forklift, self.object("pedestrian", [7, 8], [-0.5, 0]), 0)
        self.assertEqual(caution.level, "CAUTION")
        self.assertAlmostEqual(caution.ttc_s, 2.65)
        low = self.engine.evaluate(forklift, self.object("pedestrian", [3, 12], [0.5, 0]), 0)
        self.assertEqual(low.level, "LOW")
        self.assertIsNone(low.predicted_conflict_midpoint_m)

    def test_stationary_overlap_is_high_and_stationary_clear_is_low(self) -> None:
        """Zero relative speed does not imply safe: current physical footprint overlap must be HIGH."""
        forklift = self.object("forklift", [4, 8])
        overlap = self.engine.evaluate(forklift, self.object("pedestrian", [4.5, 8]), 0)
        self.assertEqual(overlap.level, "HIGH")
        self.assertEqual(overlap.ttc_s, 0)
        self.assertIsNone(overlap.unconstrained_tca_s)
        self.assertEqual(self.engine.evaluate(forklift, self.object("pedestrian", [8, 8]), 0).level, "LOW")

    def test_near_miss_caution_without_nominal_collision(self) -> None:
        """A configurable proximity advisory may occur without an actual circle collision."""
        risk = self.engine.evaluate(self.object("forklift", [3.5, 7], [0.6, 0]), self.object("pedestrian", [5, 8.6]), 0)
        self.assertEqual(risk.level, "CAUTION")
        self.assertIsNone(risk.ttc_s)
        self.assertAlmostEqual(risk.nominal_clearance_m, 0.25)

    def test_uncertainty_cannot_be_silently_zero(self) -> None:
        """Absent bounds force UNKNOWN, whereas bounded growth can elevate an otherwise LOW pair."""
        forklift, person = self.object("forklift", [3, 8]), self.object("pedestrian", [5, 8])
        self.assertEqual(self.engine.evaluate(forklift, person, 0).level, "LOW")
        missing = self.engine.evaluate(replace(forklift, position_uncertainty_m=None), person, 0)
        self.assertEqual(missing.level, "UNKNOWN")
        uncertain = self.engine.evaluate(replace(forklift, position_uncertainty_m=0.1, velocity_uncertainty_m_s=0.2),
                                          replace(person, position_uncertainty_m=0.1, velocity_uncertainty_m_s=0.2), 0)
        self.assertEqual(uncertain.level, "HIGH")
        self.assertIsNone(uncertain.ttc_s)
        self.assertAlmostEqual(uncertain.uncertainty_ttc_s, 1.125)

    def test_missing_uncalibrated_unreliable_and_stale_are_unknown(self) -> None:
        """No absent/coasted/stale object can be classified as a separated safe pair."""
        forklift, person = self.object("forklift", [3, 8]), self.object("pedestrian", [8, 8])
        self.assertEqual(CollisionRiskEngine(None).evaluate(forklift, person, 0).level, "UNKNOWN")
        self.assertEqual(CollisionRiskEngine(FloorCalibration()).evaluate(forklift, person, 0).level, "UNKNOWN")
        for bad in (None, replace(person, motion=None),
                    replace(person, motion=replace(person.motion, reliable=False, reasons=("occluded_coasting",)))):
            self.assertEqual(self.engine.evaluate(forklift, bad, 0).level, "UNKNOWN")
        self.assertEqual(self.engine.evaluate(forklift, person, 0.4).level, "UNKNOWN")

    def test_asynchronous_fresh_positions_are_aligned_and_uncertainty_aged(self) -> None:
        """Align differently timestamped fresh anchors to the same query time and grow their position error bounds."""
        forklift = self.object("forklift", [3, 8], [0.5, 0], 0, (0.1, 0.1))
        person = self.object("pedestrian", [6.95, 8], [-0.5, 0], 0.1, (0.1, 0.1))
        risk = self.engine.evaluate(forklift, person, 0.1)
        self.assertNotEqual(risk.level, "UNKNOWN")
        self.assertAlmostEqual(risk.relative_position_m[0], 3.9)
        self.assertAlmostEqual(risk.uncertainty_radius_now_m, 0.21)

    def test_invalid_class_identity_frame_and_future_support_unknown(self) -> None:
        """Wrong classes, duplicate IDs, changed calibration and unsupported forecasts are rejected rather than relabelled."""
        forklift, person = self.object("forklift", [3, 8]), self.object("pedestrian", [8, 8])
        for bad in (replace(person, label="truck"), replace(person, object_id=forklift.object_id),
                    replace(person, object_id=float("nan")),
                    replace(person, motion=replace(person.motion, calibration_id="other")),
                    self.object("pedestrian", [10.5, 8], [1, 0])):
            self.assertEqual(self.engine.evaluate(forklift, bad, 0).level, "UNKNOWN")
            json.dumps(asdict(self.engine.evaluate(forklift, bad, 0)), allow_nan=False)

    def test_invalid_metadata_and_excessive_uncertainty_unknown(self) -> None:
        """Nonfinite vectors, future measurements, inconsistent ages/speeds and excessive bounds cannot enter valid risk calculations."""
        forklift, person = self.object("forklift", [3, 8]), self.object("pedestrian", [8, 8])
        bad_motions = [replace(person.motion, velocity_m_s=(float("nan"), 0)),
                       replace(person.motion, observation_timestamp_s=1),
                       replace(person.motion, age_s=0.1), replace(person.motion, sample_count=1),
                       replace(person.motion, speed_m_s=100)]
        for motion in bad_motions:
            self.assertEqual(self.engine.evaluate(forklift, replace(person, motion=motion), 0).level, "UNKNOWN")
        for bounds in ((-1, 0), (0.6, 0), (0, 1), (float("nan"), 0)):
            self.assertEqual(self.engine.evaluate(forklift, replace(person, position_uncertainty_m=bounds[0], velocity_uncertainty_m_s=bounds[1]), 0).level, "UNKNOWN")

    def test_scene_unknown_propagation_and_high_priority(self) -> None:
        """Empty/unobserved pairs never produce aggregate LOW; known HIGH remains HIGH with explicit unknown-pair coverage."""
        forklift, person = self.object("forklift", [3, 8]), self.object("pedestrian", [8, 8])
        missing = replace(person, object_id="missing", motion=None)
        self.assertEqual(self.engine.evaluate_scene((), 0).level, "UNKNOWN")
        self.assertEqual(self.engine.evaluate_scene((forklift,), 0).level, "UNKNOWN")
        self.assertEqual(self.engine.evaluate_scene((forklift, person, missing), 0).level, "UNKNOWN")
        high_person = self.object("pedestrian", [3.5, 8])
        scene = self.engine.evaluate_scene((forklift, high_person, missing), 0)
        self.assertEqual(scene.level, "HIGH")
        self.assertIn("unknown_pairs_present", scene.reasons)

    def test_configurable_footprints_thresholds_and_finite_reports(self) -> None:
        """Different explicitly experimental footprints change risk without changing raw geometry; reports remain finite JSON."""
        forklift, person = self.object("forklift", [3, 8]), self.object("pedestrian", [5, 8])
        larger = CollisionRiskEngine(self.calibration, RiskConfig(forklift_radius_m=2))
        self.assertEqual(larger.evaluate(forklift, person, 0).level, "HIGH")
        self.assertEqual(self.engine.evaluate(forklift, person, 0).level, "LOW")
        json.dumps(asdict(larger.evaluate(forklift, person, 0)), allow_nan=False)
        self.assertEqual(json.loads(Path("configs/phase6-risk.json").read_text()), asdict(RiskConfig()))
        for extra in (dict(horizon_s=0), dict(high_ttc_s=4), dict(pedestrian_radius_m=-1), dict(caution_clearance_m=float("nan"))):
            with self.assertRaises(ValueError):
                RiskConfig(**extra)


class CollisionExperimentTests(unittest.TestCase):
    """Check independently obtained scenario contact times and non-optimistic warning/abstention accounting."""

    def test_independent_oracle_known_contact_times_and_near_misses(self) -> None:
        """Dense GT contact agrees with hand-derived event times and leaves true near-miss cases conflict-free."""
        self.assertAlmostEqual(oracle_contact_time("crossing", 0, 6), (3 - 1.35 / math.sqrt(2)) / 0.6, places=8)
        self.assertAlmostEqual(oracle_contact_time("approaching", 0, 6), 4.65, places=8)
        self.assertAlmostEqual(oracle_contact_time("stationary_target", 0, 6), 5.25, places=8)
        self.assertIsNone(oracle_contact_time("near_miss", 0, 6))
        self.assertIsNone(oracle_contact_time("close_near_miss", 0, 6))

    def test_unknown_is_missed_not_safe_and_post_contact_is_excluded(self) -> None:
        """Unknown conflict frames count as misses; late warnings have negative lead and cannot erase an event miss."""
        rows = [{"timestamp_s": 0.0, "gt_contact_within_horizon": True, "risk": {"level": "UNKNOWN"}},
                {"timestamp_s": 0.5, "gt_contact_within_horizon": True, "risk": {"level": "LOW"}},
                {"timestamp_s": 1.5, "gt_contact_within_horizon": True, "risk": {"level": "HIGH"}}]
        score = score_sequence(rows, 1)
        self.assertEqual(score["missed_conflict_frames"], 2)
        self.assertEqual(score["unknown_during_conflict_frames"], 1)
        self.assertEqual(score["low_during_conflict_frames"], 1)
        self.assertTrue(score["missed_event"])
        self.assertEqual(score["any_warning_lead_time_s"], -0.5)
        self.assertIsNone(score["warning_lead_time_s"])
        self.assertTrue(score["no_warning_at_last_precontact_query"])
        self.assertEqual(score["post_contact_frames_excluded"], 1)
        report = markdown_report({"summary": {"example": aggregate_scores([{"metrics": score}])}, "sequences": []})
        self.assertIn("| example | 1 | 1 | 2 | 1 | 1 | 0 | 0 | unavailable |", report)

    def test_early_unrelated_warning_does_not_hide_a_missed_event(self) -> None:
        """A warning before the GT conflict horizon cannot earn event credit if all actual conflict-window samples are LOW."""
        rows = [{"timestamp_s": 0, "gt_contact_within_horizon": False, "risk": {"level": "CAUTION"}},
                {"timestamp_s": 2, "gt_contact_within_horizon": True, "risk": {"level": "LOW"}}]
        score = score_sequence(rows, 3)
        self.assertTrue(score["missed_event"])
        self.assertIsNone(score["warning_lead_time_s"])
        self.assertEqual(score["any_warning_lead_time_s"], 3)

    def test_synthetic_experiment_accounting_and_conflict_visualization(self) -> None:
        """Run both ideal and calibrated modes against independent GT, preserving all outcomes and unknown occlusion records."""
        report, records = run_experiment(repeats=1)
        self.assertEqual(report["pair_queries"], 1342)
        self.assertEqual(len(report["sequences"]), 22)
        self.assertEqual(render_conflict(records, "crossing", 2, RiskConfig()).shape, (800, 850, 3))
        for row in records:
            if row["scenario"] == "occluded_crossing" and 3 <= row["timestamp_s"] < 4.2:
                self.assertEqual(row["risk"]["level"], "UNKNOWN")
        for summary in report["summary"].values():
            self.assertEqual(summary["missed_conflict_frames"], summary["low_during_conflict_frames"] + summary["unknown_during_conflict_frames"])
        json.dumps(report, allow_nan=False)

    def test_headless_runner_protects_previous_evidence(self) -> None:
        """Generate offline conflict previews and refuse any output directory that already exists."""
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main(["--repeats", "1", "--output", str(output)]), 0)
            report = json.loads((output / "report.json").read_text())
            self.assertTrue(report["previous_modules_and_artifacts_unchanged"])
            self.assertIsNone(report["real_world_collision_metrics"])
            previous = (output / "report.json").read_bytes()
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(["--output", str(output)])
            self.assertEqual((output / "report.json").read_bytes(), previous)


if __name__ == "__main__":
    unittest.main()
