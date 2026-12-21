"""Hand-computed identity examples and generated scenarios validate metrics without external videos/models."""

import itertools
import unittest

import numpy as np

from factoryshield.tracking_evaluation import evaluate_tracking, maximum_assignment, validate_sequence
from factoryshield.tracking_scenarios import SCENARIO_NAMES, make_sequence, render_frame
from scripts.prepare_public_tracking_sample import visible_targets


class TrackingEvaluationTests(unittest.TestCase):
    """Check metrics against exact arithmetic, including identity changes that frame-only accuracy cannot reveal."""

    def sequence(self, frames: int = 5) -> dict:
        """Generate one stationary, perfectly annotated identity for an independently computed metric fixture."""
        return {"schema_version": 1, "name": "fixture", "kind": "synthetic", "fps": 10,
                "frames": [{"frame": number, "timestamp_s": (number - 1) / 10, "detections": [],
                            "ground_truth": [{"id": 1, "label": "person", "box": [10, 10, 40, 70]}]}
                           for number in range(1, frames + 1)]}

    def predicted(self, identity: int = 10, label: str = "person") -> dict:
        """Return a perfect spatial match with a configurable predicted identity/class."""
        return {"id": identity, "label": label, "box": [10, 10, 40, 70]}

    def test_perfect_tracking_and_class_micro_metrics(self) -> None:
        """A single persistent identity gets unit IDF1 and no switches/fragments."""
        result = evaluate_tracking(self.sequence(), [[self.predicted()] for _ in range(5)])
        self.assertEqual(result["overall"]["IDF1"], 1)
        self.assertEqual(result["overall"]["id_switches"], 0)
        self.assertEqual(result["overall"]["fragmentations"], 0)
        self.assertIsNone(result["per_class"]["forklift"]["IDF1"])

    def test_gap_then_identity_switch_global_idf1(self) -> None:
        """Four matched boxes split across two IDs yield IDTP=2 and IDF1=4/9, not frame recall 4/5."""
        predictions = [[self.predicted(10)], [], [self.predicted(10)], [self.predicted(11)], [self.predicted(11)]]
        result = evaluate_tracking(self.sequence(), predictions)["overall"]
        self.assertEqual(result["true_positives"], 4)
        self.assertEqual(result["id_switches"], 1)
        self.assertEqual(result["fragmentations"], 1)
        self.assertEqual(result["IDTP"], 2)
        self.assertEqual(result["IDFN"], 3)
        self.assertEqual(result["IDFP"], 2)
        self.assertAlmostEqual(result["IDF1"], 4 / 9)

    def test_same_id_gap_fragment_without_switch(self) -> None:
        """A recovered ID can avoid an identity switch while still fragmenting its observed trajectory."""
        outputs = [[self.predicted()], [self.predicted()], [], [self.predicted()], [self.predicted()]]
        result = evaluate_tracking(self.sequence(), outputs)["overall"]
        self.assertEqual(result["fragmentations"], 1)
        self.assertEqual(result["id_switches"], 0)
        self.assertAlmostEqual(result["IDF1"], 8 / 9)

    def test_unobservable_gt_gap_not_fragmentation(self) -> None:
        """Absence from annotated visible GT is not counted as a detector miss or an untracked visible segment."""
        sequence = self.sequence(3)
        sequence["frames"][1]["ground_truth"] = []
        result = evaluate_tracking(sequence, [[self.predicted()], [], [self.predicted()]])["overall"]
        self.assertEqual(result["fragmentations"], 0)
        self.assertEqual(result["false_negatives"], 0)

    def test_wrong_class_cannot_match(self) -> None:
        """A forklift label on a person box creates both a false positive and false negative, never a match."""
        result = evaluate_tracking(self.sequence(1), [[self.predicted(label="forklift")]])["overall"]
        self.assertEqual(result["IDF1"], 0)
        self.assertEqual(result["false_positives"], 1)
        self.assertEqual(result["false_negatives"], 1)

    def test_empty_or_missing_predictions(self) -> None:
        """Distinguish undefined empty evaluation from a zero-score tracker that misses actual GT."""
        sequence = self.sequence(2)
        self.assertEqual(evaluate_tracking(sequence, [[], []])["overall"]["IDF1"], 0)
        for frame in sequence["frames"]:
            frame["ground_truth"] = []
        self.assertIsNone(evaluate_tracking(sequence, [[], []])["overall"]["IDF1"])
        self.assertEqual(evaluate_tracking(sequence, [[self.predicted()], []])["overall"]["IDFP"], 1)

    def test_duplicate_class_changing_and_missing_ids_rejected(self) -> None:
        """Reject impossible identity annotations and truncated prediction timelines before scoring."""
        sequence = self.sequence(2)
        with self.assertRaises(ValueError):
            evaluate_tracking(sequence, [[self.predicted(), self.predicted()], []])
        with self.assertRaises(ValueError):
            evaluate_tracking(sequence, [[self.predicted()], [self.predicted(label="forklift")]])
        with self.assertRaises(ValueError):
            evaluate_tracking(sequence, [[]])
        sequence["frames"][1]["ground_truth"][0]["label"] = "forklift"
        with self.assertRaises(ValueError):
            validate_sequence(sequence)

    def test_detection_only_data_cannot_claim_identity_accuracy(self) -> None:
        """Prevent single-image/slideshow or unannotated detections from being treated as tracking GT."""
        sequence = self.sequence(1)
        sequence["kind"] = "detections_only"
        del sequence["frames"][0]["ground_truth"]
        with self.assertRaisesRegex(ValueError, "ground truth"):
            evaluate_tracking(sequence, [[]])

    def test_global_assignment_is_optimal_not_greedy(self) -> None:
        """Compare the LAP solution with brute-force optimum on a small nontrivial rectangular example."""
        weights = np.array([[9, 8, 1], [8, 1, 0]], dtype=float)
        actual = sum(weights[row, column] for row, column in maximum_assignment(weights))
        expected = max(sum(weights[row, column] for row, column in enumerate(columns))
                       for columns in itertools.permutations(range(3), 2))
        self.assertEqual(actual, expected)
        self.assertEqual(actual, 16)

    def test_generated_scenarios_are_reproducible_with_independent_gt(self) -> None:
        """Generate all required situations deterministically and keep misses out of detections, not GT."""
        for name in SCENARIO_NAMES:
            sequence = make_sequence(name)
            self.assertEqual(sequence, make_sequence(name))
            validate_sequence(sequence)
            image = render_frame(sequence, sequence["frames"][0])
            self.assertEqual(image.shape, (480, 640, 3))
        occlusion = make_sequence("occlusion_and_misses")["frames"][33]
        self.assertEqual(len(occlusion["ground_truth"]), 3)
        self.assertEqual(len(occlusion["detections"]), 2)
        stationary = make_sequence("stationary_reappearance")["frames"]
        self.assertFalse(stationary[0]["ground_truth"])
        self.assertEqual(stationary[20]["ground_truth"][0]["box"], stationary[40]["ground_truth"][0]["box"])

    def test_public_gt_conversion_ignores_non_targets_and_3d_fields(self) -> None:
        """Use visible 2D Person/Forklift boxes only, logging clip/degenerate changes and never relabeling pallet trucks."""
        sample = [{"object type": "Forklift", "object id": 0, "2d bounding box visible": {"Camera_0000": [-2, 4, 25, 40]}},
                  {"object type": "PalletTruck", "object id": 1, "2d bounding box visible": {"Camera_0000": [1, 4, 25, 40]}},
                  {"object type": "Person", "object id": 2, "2d bounding box visible": {"Camera_0000": [5, 4, 5, 40]}}]
        targets, changes = visible_targets(sample, "Camera_0000", 100, 100)
        self.assertEqual(targets, [{"id": 1, "label": "forklift", "box": [0.0, 4.0, 25.0, 40.0]}])
        self.assertEqual(changes["clipped_to_image_bounds"], 1)
        self.assertEqual(changes["nonpositive_visible_area_excluded"], 1)


if __name__ == "__main__":
    unittest.main()
