"""Test replay timing boundaries and safe acquisition helpers with generated inputs and fake network responses."""

import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from factoryshield.tracking import Position, TrackedObject, TrackerConfig, TrackingResult
from factoryshield.tracking_benchmark import replay_sequence
from factoryshield.tracking_evaluation import validate_sequence
from factoryshield.tracking_scenarios import make_sequence
from scripts.download_tracking_sample import bounded_download


class TrackingBenchmarkTests(unittest.TestCase):
    """Verify no detector is called in tracking-only replay and no unverified downloaded bytes are promoted."""

    def test_replay_has_separate_warmup_and_complete_measured_timeline(self) -> None:
        """Discard warm-up identity state and measure every frame on a second tracker instance."""
        sequence = make_sequence("multiple_cross_class")
        instances = []

        def factory(name, config):
            """Return a fake tracker that deterministically exposes only the first detector box."""
            calls = []

            def update(detections, frame_number, timestamp_s):
                """Record input order and construct a predictable observation without a neural network."""
                calls.append(frame_number)
                detection = detections[0]
                track = TrackedObject(1, "pedestrian", 0.9, detection.box,
                                      (Position(frame_number, timestamp_s, (0, 0)),))
                return TrackingResult((track,), (), (), 0.1)

            instance = SimpleNamespace(update=update, calls=calls)
            instances.append(instance)
            return instance

        with patch("factoryshield.tracking_benchmark.create_tracker", side_effect=factory):
            result = replay_sequence(sequence, "bytetrack", TrackerConfig())
        self.assertEqual(instances[0].calls, [1, 2, 3, 4, 5])
        self.assertEqual(instances[1].calls, list(range(1, 81)))
        self.assertEqual(len(result["update_ms"]), 80)
        self.assertEqual(len(result["predictions"]), 80)
        self.assertGreater(result["latency"]["update_only_fps"], 0)

    def test_generated_paths_actually_cross_before_sequence_end(self) -> None:
        """Ensure crossing fixtures continue after intersection rather than stopping at first contact."""
        sequence = make_sequence("same_class_crossing")
        first, last = sequence["frames"][0]["ground_truth"], sequence["frames"][-1]["ground_truth"]
        self.assertLess(first[0]["box"][0], first[1]["box"][0])
        self.assertGreater(last[0]["box"][0], last[1]["box"][0])

    def test_invalid_sequence_clocks_and_missing_gt_fail(self) -> None:
        """Validate all frames before invoking a backend on a malformed replay sequence."""
        sequence = make_sequence("long_occlusion")
        sequence["frames"][1]["timestamp_s"] = 0
        with self.assertRaises(ValueError):
            validate_sequence(sequence)
        sequence = make_sequence("long_occlusion")
        del sequence["frames"][2]["ground_truth"]
        with self.assertRaises(ValueError):
            validate_sequence(sequence)

    def test_bounded_download_rejects_overflow_and_wrong_hash(self) -> None:
        """Never promote oversized/unverified data to the final filename, without any actual network call."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("scripts.download_tracking_sample.urllib.request.urlopen", return_value=io.BytesIO(b"too long")):
                with self.assertRaisesRegex(ValueError, "exceeds"):
                    bounded_download("https://example.invalid", root / "overflow", 2)
            self.assertFalse((root / "overflow").exists())
            with patch("scripts.download_tracking_sample.urllib.request.urlopen", return_value=io.BytesIO(b"valid sized")):
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    bounded_download("https://example.invalid", root / "wrong", 20, "0" * 64)
            self.assertFalse((root / "wrong").exists())


if __name__ == "__main__":
    unittest.main()
