"""Exercise both actual association adapters on generated boxes, never download or load a detection model."""

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from factoryshield.cli import main
from factoryshield.detection import Detection, DetectionResult
from factoryshield.tracking import (
    TRACKER_NAMES, Position, TrackedObject, Tracker, TrackerConfig, create_tracker, draw_tracks,
)


class TrackingTests(unittest.TestCase):
    """Verify class isolation, identity lifetime, observations and bounded memory using installed tracker code."""

    @classmethod
    def setUpClass(cls) -> None:
        """Isolate library settings in temporary storage and disable all remote integrations before importing backends."""
        cls.directory = tempfile.TemporaryDirectory()
        cls.environment = patch.dict(os.environ, {"YOLO_CONFIG_DIR": cls.directory.name,
                                                   "YOLO_OFFLINE": "true", "ULTRALYTICS_API_KEY": ""})
        cls.environment.start()
        from factoryshield.local_runtime import disable_external_logging

        disable_external_logging()

    @classmethod
    def tearDownClass(cls) -> None:
        """Restore environment variables and remove temporary settings without touching user configuration."""
        cls.environment.stop()
        cls.directory.cleanup()

    def observation(self, left: int = 30, confidence: float = 0.9, label: str = "pedestrian") -> Detection:
        """Create one deterministic positive-area detection with an independently selectable class/score."""
        return Detection(label, confidence, (left, 50, left + 45, 140))

    def test_ids_persist_for_both_classes_and_input_reordering(self) -> None:
        """Keep separate IDs even for identical person/forklift boxes and shuffled detector row order."""
        for name in TRACKER_NAMES:
            tracker = create_tracker(name)
            self.assertIsInstance(tracker, Tracker)
            first = tracker.update((self.observation(), self.observation(label="forklift")), 1, 0)
            second = tracker.update((self.observation(31, label="forklift"), self.observation(31)), 2, 0.1)
            self.assertEqual({track.label: track.track_id for track in first.tracks},
                             {track.label: track.track_id for track in second.tracks})
            self.assertEqual(len({track.track_id for track in first.tracks}), 2)

    def test_misses_retain_id_without_fake_observations(self) -> None:
        """Recover short gaps with the same ID, but output no inferred boxes/history during missing frames."""
        for name in TRACKER_NAMES:
            tracker = create_tracker(name)
            first = tracker.update((self.observation(),), 1, 0).tracks[0]
            for number in range(2, 5):
                missed = tracker.update((), number, (number - 1) / 10)
                self.assertEqual(missed.tracks, ())
                self.assertEqual(missed.lost_ids, (first.track_id,))
                self.assertEqual(len(tracker.histories[first.track_id]), 1)
            recovered = tracker.update((self.observation(),), 5, 0.4).tracks[0]
            self.assertEqual(recovered.track_id, first.track_id)
            self.assertEqual([point.frame_number for point in recovered.history], [1, 5])

    def test_low_scores_rescue_but_do_not_start_tracks(self) -> None:
        """Allow ByteTrack's second-stage low-confidence update without admitting weak new objects."""
        for name in TRACKER_NAMES:
            tracker = create_tracker(name)
            first = tracker.update((self.observation(),), 1, 0).tracks[0]
            result = tracker.update((self.observation(31, 0.2), self.observation(300, 0.2)), 2, 0.1)
            self.assertEqual(len(result.tracks), 1)
            self.assertEqual(result.tracks[0].track_id, first.track_id)
            self.assertAlmostEqual(result.tracks[0].confidence, 0.2)

    def test_expiry_reappearance_and_history_cleanup(self) -> None:
        """Expire old identities and issue a new one after a gap longer than the configured buffer."""
        for name in TRACKER_NAMES:
            tracker = create_tracker(name, TrackerConfig(buffer_frames=2))
            original = tracker.update((self.observation(),), 1, 0).tracks[0].track_id
            for number in range(2, 5):
                result = tracker.update((), number, (number - 1) / 10)
            self.assertEqual(result.expired_ids, (original,))
            self.assertNotIn(original, tracker.histories)
            tracker.update((self.observation(),), 5, 0.4)
            revived = tracker.update((self.observation(),), 6, 0.5).tracks[0]
            self.assertNotEqual(revived.track_id, original)

    def test_stationary_late_birth_requires_confirmation(self) -> None:
        """Track stationary objects and respect backend confirmation for new objects after frame one."""
        for name in TRACKER_NAMES:
            tracker = create_tracker(name)
            tracker.update((), 1, 0)
            self.assertEqual(tracker.update((self.observation(),), 2, 0.1).tracks, ())
            confirmed = tracker.update((self.observation(),), 3, 0.2).tracks[0]
            same = tracker.update((self.observation(),), 4, 0.3).tracks[0]
            self.assertEqual(confirmed.track_id, same.track_id)

    def test_histories_are_bounded_timestamped_snapshots(self) -> None:
        """Store measured centers only and bound histories without resetting active IDs."""
        tracker = create_tracker("bytetrack", TrackerConfig(history_points=2))
        for number in range(1, 5):
            result = tracker.update((self.observation(30 + number),), number, (number - 1) / 10)
        history = result.tracks[0].history
        self.assertEqual([point.frame_number for point in history], [3, 4])
        self.assertEqual(history[-1].timestamp_s, 0.3)
        self.assertEqual(history[-1].center, (56.5, 95))
        snapshot = tracker.histories
        snapshot.clear()
        self.assertTrue(tracker.histories)

    def test_interleaved_adapters_have_no_shared_id_state(self) -> None:
        """Construct another adapter mid-stream without corrupting the first adapter's existing/new identities."""
        for name in TRACKER_NAMES:
            first = create_tracker(name)
            first.update((self.observation(),), 1, 0)
            other = create_tracker(name)
            other.update((self.observation(200),), 1, 0)
            first.update((self.observation(), self.observation(300)), 2, 0.1)
            result = first.update((self.observation(), self.observation(300)), 3, 0.2)
            self.assertEqual({track.track_id for track in result.tracks}, {1, 2})

    def test_reset_is_a_new_session(self) -> None:
        """Explicit reset clears every class backend/history and restarts frame numbering for another sequence."""
        tracker = create_tracker("botsort")
        tracker.update((self.observation(),), 1, 0)
        tracker.reset()
        self.assertEqual(tracker.histories, {})
        result = tracker.update((self.observation(label="forklift"),), 1, 0)
        self.assertEqual(result.tracks[0].track_id, 1)
        self.assertEqual(len(result.tracks[0].history), 1)

    def test_invalid_timestamps_frames_labels_and_boxes(self) -> None:
        """Fail before association on skipped frames, duplicate clocks, unknown vehicle labels or invalid geometry."""
        tracker = create_tracker("bytetrack")
        tracker.update((self.observation(),), 1, 0)
        for frame, timestamp in ((3, 0.1), (2, 0), (2, float("nan")), (2, -1)):
            with self.subTest(frame=frame, timestamp=timestamp), self.assertRaises(ValueError):
                tracker.update((), frame, timestamp)
        for detection in (self.observation(label="truck"), self.observation(confidence=float("inf")),
                          Detection("person", 0.9, (0, 0, 0, 20))):
            with self.subTest(detection=detection), self.assertRaises(ValueError):
                tracker.update((detection,), 2, 0.1)
        self.assertEqual(tracker.update((self.observation(),), 2, 0.1).tracks[0].track_id, 1)

    def test_invalid_configuration_and_backend(self) -> None:
        """Reject unsupported trackers and malformed confidence/history configuration before backend loading."""
        with self.assertRaises(ValueError):
            create_tracker("not-a-tracker")
        for values in ({"low_confidence": 0.6}, {"new_track_confidence": 0.4},
                       {"history_points": 0}, {"buffer_frames": -1}, {"match_threshold": float("nan")}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                TrackerConfig(**values)

    def test_botsort_has_no_camera_transform_or_reid(self) -> None:
        """Verify the actual installed BoT-SORT settings cannot trigger geometry estimation or appearance downloads."""
        tracker = create_tracker("botsort")
        for backend in tracker._backends.values():
            self.assertIsNone(backend.gmc.method)
            self.assertIsNone(backend.encoder)
            self.assertFalse(backend.args.with_reid)

    def test_rendering_preserves_frame_and_breaks_occlusion_trail(self) -> None:
        """Draw IDs/trails on a copy and never connect measured points across a missing frame."""
        history = (Position(1, 0, (20, 20)), Position(2, 0.1, (22, 22)), Position(4, 0.3, (50, 50)))
        track = TrackedObject(7, "pedestrian", 0.9, (10, 10, 60, 90), history)
        frame = np.zeros((120, 180, 3), np.uint8)
        with patch("factoryshield.tracking.cv2.line", wraps=cv2.line) as line:
            rendered = draw_tracks(frame, (track,))
        self.assertEqual(line.call_count, 1)
        self.assertFalse(frame.any())
        self.assertTrue(rendered.any())

    def test_headless_cli_both_adapters_logs_observations_and_eof(self) -> None:
        """Reuse actual video capture/CLI and trackers with a fake detector; verify timestamped missed-frame logs."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "test.avi"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 160))
            self.assertTrue(writer.isOpened())
            try:
                for _ in range(5):
                    writer.write(np.zeros((160, 160, 3), np.uint8))
            finally:
                writer.release()
            for name in TRACKER_NAMES:
                detector = MagicMock(device="cpu", supported_classes=("pedestrian", "forklift"))
                detector.detect.side_effect = [DetectionResult((), 1) if number == 3 else
                                              DetectionResult((self.observation(),), 1) for number in range(1, 6)]
                log = root / f"{name}.jsonl"
                with patch("factoryshield.cli.create_detector", return_value=detector) as factory, redirect_stdout(io.StringIO()):
                    code = main(["--video", str(video), "--track", "--tracker", name, "--track-log", str(log), "--no-display"])
                self.assertEqual(code, 0)
                self.assertEqual(factory.call_args.args[1], 0.1)
                rows = [json.loads(line) for line in log.read_text().splitlines()]
                self.assertEqual(len(rows), 6)
                self.assertEqual(rows[3]["tracks"], [])
                self.assertEqual(rows[3]["lost_ids"], [1])
                self.assertEqual(rows[5]["tracks"][0]["position"]["timestamp_s"], 0.4)


if __name__ == "__main__":
    unittest.main()
