"""Check bounded threshold diagnostics with exact tiny fixtures, not model downloads."""

from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from factoryshield.diagnostics import (cached_digest, calibration_sweep, detector_metrics, distribution,
                                      filtered_sequence, forklift_diagnostics, precision_recall,
                                      select_configuration, spatial_matches, validate_cache_pair)


class DiagnosticTests(unittest.TestCase):
    """Verify class-aware matching, score censoring, size accounting and calibration-only selection."""

    def sequence(self) -> dict:
        """Build a complete single-frame scene with one pedestrian and one tiny forklift."""
        return {"schema_version": 1, "name": "fixture", "kind": "synthetic", "fps": 30,
                "width": 1920, "height": 1080, "detector": {"confidence": 0.1, "image_size": 640},
                "frames": [{"frame": 1, "timestamp_s": 0,
                            "ground_truth": [{"id": 1, "label": "person", "box": [0, 0, 10, 20]},
                                             {"id": 2, "label": "forklift", "box": [30, 30, 31, 38]}],
                            "detections": [{"label": "pedestrian", "confidence": 0.8, "box": [0, 0, 10, 20]},
                                           {"label": "forklift", "confidence": 0.2, "box": [30, 30, 31, 38]}]}]}

    def test_threshold_boundary_and_input_preservation(self) -> None:
        """Keep equality at a threshold and never modify the shared cache/ground truth."""
        sequence = self.sequence()
        original = deepcopy(sequence)
        self.assertEqual(len(filtered_sequence(sequence, 0.2)["frames"][0]["detections"]), 2)
        self.assertEqual(len(filtered_sequence(sequence, 0.3)["frames"][0]["detections"]), 1)
        self.assertEqual(sequence, original)

    def test_censored_invalid_thresholds(self) -> None:
        """Reject unavailable below-floor scores, nonfinite probabilities and confidence above one."""
        for confidence in (0.09, float("nan"), float("inf"), 1.01):
            with self.subTest(confidence=confidence), self.assertRaises(ValueError):
                filtered_sequence(self.sequence(), confidence)

    def test_detection_precision_recall_duplicates_and_wrong_class(self) -> None:
        """A duplicate is one FP, not a second TP; wrong classes cannot match even identical boxes."""
        sequence = self.sequence()
        sequence["frames"][0]["detections"].append(sequence["frames"][0]["detections"][1].copy())
        metrics = detector_metrics(sequence)
        self.assertEqual(metrics["overall"]["true_positives"], 2)
        self.assertEqual(metrics["per_class"]["forklift"]["false_positives"], 1)
        self.assertEqual(metrics["per_class"]["forklift"]["precision"], 0.5)
        sequence["frames"][0]["detections"][0]["label"] = "forklift"
        metrics = detector_metrics(sequence)
        self.assertEqual(metrics["per_class"]["pedestrian"]["false_negatives"], 1)
        self.assertIsNone(metrics["per_class"]["pedestrian"]["precision"])

    def test_matching_prioritizes_cardinality_before_iou(self) -> None:
        """Two valid moderate overlaps beat one perfect overlap and one invalid pair."""
        with patch("factoryshield.diagnostics.overlap_matrix", return_value=np.array([[1.0, 0.51], [0.51, 0.49]])):
            self.assertEqual(set(spatial_matches([{}, {}], [{}, {}])), {(0, 1), (1, 0)})

    def test_empty_scene_and_absent_predictions(self) -> None:
        """Empty precision is undefined, but missing known GT gives zero recall and F1."""
        self.assertIsNone(distribution([])["quantiles"])
        metrics = detector_metrics(filtered_sequence(self.sequence(), 1))
        self.assertIsNone(metrics["overall"]["precision"])
        self.assertEqual(metrics["overall"]["recall"], 0)
        self.assertEqual(precision_recall(dict(true_positives=0, false_positives=0, false_negatives=0))["F1"], None)
        sequence = self.sequence()
        sequence["kind"] = "detections_only"
        with self.assertRaises(ValueError):
            detector_metrics(sequence)

    def test_forklift_subpixel_size_and_confidence_accounting(self) -> None:
        """Retain a 1x8 visible target and distinguish projected size from source pixels."""
        result = forklift_diagnostics(self.sequence())
        self.assertEqual(result["gt_visible_width_px"]["quantiles"]["median"], 1)
        self.assertEqual(result["projected_short_side_below_one_px"], 1)
        self.assertEqual(result["size_bin_support"], [1, 0, 0])
        self.assertEqual(result["size_bin_true_positives"], [1, 0, 0])
        self.assertEqual(result["matched_confidence"]["count"], 1)
        self.assertEqual(result["unmatched_confidence"]["count"], 0)

    def test_sweep_has_exactly_24_identical_input_combinations(self) -> None:
        """The fixed grid is finite and every tracker/profile sees the original unmodified sequence."""
        sequence = self.sequence()
        with patch("factoryshield.diagnostics.evaluate_configuration", return_value={}) as evaluate:
            self.assertEqual(len(calibration_sweep(sequence)), 24)
        self.assertEqual(evaluate.call_count, 24)
        self.assertTrue(all(call.args[0] is sequence for call in evaluate.call_args_list))

    def test_selection_macro_class_balance_and_no_evaluation_argument(self) -> None:
        """Balanced per-class F1 beats person-dominated IDF1; empty calibration is rejected."""
        base = {"tracker": "bytetrack", "detector_confidence": 0.1,
                "tracker_configuration": {"new_track_confidence": 0.6},
                "tracking": {"per_class": {"pedestrian": {"F1": 1.0}, "forklift": {"F1": 0.0}},
                             "overall": {"IDF1": 0.9, "false_positives": 0}}}
        balanced = deepcopy(base)
        balanced["tracking"]["per_class"] = {"pedestrian": {"F1": 0.8}, "forklift": {"F1": 0.6}}
        balanced["tracking"]["overall"]["IDF1"] = 0.7
        self.assertIs(select_configuration([base, balanced]), balanced)
        with self.assertRaises(ValueError):
            select_configuration([])

    def test_digest_changes_with_threshold_and_is_repeatable(self) -> None:
        """Link the exact filtered cache prefix to later fresh timed detection inputs."""
        self.assertEqual(cached_digest(self.sequence(), 0.1, 1), cached_digest(self.sequence(), 0.1, 1))
        self.assertNotEqual(cached_digest(self.sequence(), 0.1, 1), cached_digest(self.sequence(), 0.5, 1))

    def test_resolution_cache_alignment_and_provenance(self) -> None:
        """Different resolution detections are allowed, but misaligned GT, weights and frame offsets are not."""
        reference = self.sequence()
        reference.update(source_video_sha256="video", source_gt_sha256="truth", weights_sha256="model")
        reference["frames"][0]["source_frame"] = 0
        candidate = deepcopy(reference)
        candidate["detector"]["image_size"] = 960
        candidate["frames"][0]["detections"] = []
        validate_cache_pair(reference, candidate)
        candidate["frames"][0]["source_frame"] = 1
        with self.assertRaises(ValueError):
            validate_cache_pair(reference, candidate)
        candidate["frames"][0]["source_frame"] = 0
        candidate["weights_sha256"] = "another_model"
        with self.assertRaises(ValueError):
            validate_cache_pair(reference, candidate)


if __name__ == "__main__":
    unittest.main()
