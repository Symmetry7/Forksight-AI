"""Exercise real file decoding using a temporary, synthetic MJPEG video."""

from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from factoryshield.cli import draw_overlay, main
from factoryshield.video_stream import VideoStream
from factoryshield.detection import DetectionResult


class VideoStreamTests(unittest.TestCase):
    """Verify capture, metadata, error handling, and cleanup without a camera."""

    def setUp(self) -> None:
        """Write twelve colored frames to a fresh temporary video for each test."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.video_path = Path(directory.name) / "synthetic.avi"
        writer = cv2.VideoWriter(str(self.video_path),
                                 cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (320, 240))
        try:
            self.assertTrue(writer.isOpened(), "MJPEG video writer is unavailable")
            for frame_index in range(12):
                frame = np.full((240, 320, 3), frame_index * 20, dtype=np.uint8)
                writer.write(frame)
        finally:
            writer.release()

    def test_metadata_frames_and_end_of_video(self) -> None:
        """Check metadata and decode all frames, including stable EOF behavior."""
        with VideoStream(self.video_path) as stream:
            self.assertEqual((stream.width, stream.height), (320, 240))
            self.assertAlmostEqual(stream.source_fps, 10.0, places=1)
            self.assertEqual(stream.frame_count, 12)
            frames = []
            while (frame := stream.read()) is not None:
                frames.append(frame)
            self.assertEqual(len(frames), 12)
            self.assertEqual(stream.frame_number, 12)
            self.assertEqual(frames[0].shape, (240, 320, 3))
            self.assertLess(frames[0].mean(), frames[-1].mean())
            self.assertGreater(stream.processing_fps, 0)
            self.assertIsNone(stream.read())
        with self.assertRaisesRegex(RuntimeError, "closed"):
            stream.read()
        stream.release()

    def test_processing_fps_uses_elapsed_time(self) -> None:
        """Use controlled timestamps to verify the throughput calculation."""
        with VideoStream(self.video_path) as stream:
            with patch("factoryshield.video_stream.perf_counter", side_effect=[10, 10.25]):
                stream.read()
                self.assertEqual(stream.processing_fps, 0)
                stream.read()
                self.assertEqual(stream.processing_fps, 4)

    def test_missing_file(self) -> None:
        """Reject a nonexistent file before asking OpenCV to open it."""
        with self.assertRaises(FileNotFoundError):
            VideoStream(self.video_path.with_name("missing.avi"))

    def test_invalid_file(self) -> None:
        """Reject an existing file that is not a decodable video."""
        invalid_path = self.video_path.with_name("invalid.avi")
        invalid_path.write_text("not a video", encoding="utf-8")
        with self.assertRaises(RuntimeError):
            VideoStream(invalid_path)

    def test_context_releases_after_exception(self) -> None:
        """Ensure caller errors still close the real video capture."""
        with self.assertRaisesRegex(ValueError, "caller failure"):
            with VideoStream(self.video_path) as stream:
                raise ValueError("caller failure")
        with self.assertRaisesRegex(RuntimeError, "closed"):
            stream.read()

    def test_overlay_preserves_original(self) -> None:
        """Render the diagnostic text without changing the captured frame."""
        with VideoStream(self.video_path) as stream:
            frame = stream.read()
            original = frame.copy()
            display = draw_overlay(frame, stream)
            np.testing.assert_array_equal(frame, original)
            self.assertEqual(display.shape, frame.shape)
            self.assertTrue(np.any(display != frame))

    def test_headless_cli(self) -> None:
        """Run the CLI against the synthetic video without a desktop window."""
        output = io.StringIO()
        with redirect_stdout(output):
            result = main(["--video", str(self.video_path), "--no-display"])
        self.assertEqual(result, 0)
        self.assertIn("End of video.", output.getvalue())
        self.assertIn("Frames read: 12", output.getvalue())

    def test_cli_missing_file(self) -> None:
        """Return an actionable CLI error and a nonzero exit code for bad paths."""
        output = io.StringIO()
        with redirect_stderr(output):
            result = main(["--video", str(self.video_path.with_name("missing.avi")),
                           "--no-display"])
        self.assertEqual(result, 1)
        self.assertIn("does not exist", output.getvalue())

    def test_headless_detection_cli(self) -> None:
        """Process every synthetic frame and report model limitations and inference time."""
        output = io.StringIO()
        errors = io.StringIO()
        with patch("factoryshield.cli.create_detector") as detector:
            detector.return_value.device = "cpu"
            detector.return_value.supported_classes = ("pedestrian",)
            detector.return_value.detect.return_value = DetectionResult((), 12.5)
            with redirect_stdout(output), redirect_stderr(errors):
                result = main(["--video", str(self.video_path), "--detect",
                               "--confidence", "0.7", "--no-display"])
            detector.assert_called_once_with("yolo11n.pt", 0.7, "cpu", 640)
            self.assertEqual(detector.return_value.detect.call_count, 12)
        self.assertEqual(result, 0)
        self.assertIn("forklift detection", errors.getvalue())
        self.assertIn("Last inference: 12.5 ms", output.getvalue())
        self.assertIn("Processing FPS:", output.getvalue())

    def test_detection_failure_releases_capture(self) -> None:
        """Release the video and return an error if model inference fails midstream."""
        with patch("factoryshield.cli.create_detector") as detector:
            detector.return_value.device = "cpu"
            detector.return_value.supported_classes = ("pedestrian", "forklift")
            detector.return_value.detect.side_effect = RuntimeError("inference failed")
            with patch.object(VideoStream, "release", autospec=True,
                              side_effect=VideoStream.release) as release:
                with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    result = main(["--video", str(self.video_path), "--detect", "--no-display"])
                release.assert_called_once()
        self.assertEqual(result, 1)

    def test_invalid_cli_confidence(self) -> None:
        """Reject invalid thresholds at argument parsing without opening a camera."""
        for confidence in ("-0.1", "1.1", "nan", "inf"):
            with self.subTest(confidence=confidence), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    main(["--confidence", confidence])
                self.assertEqual(error.exception.code, 2)

    def test_camera_open_failure(self) -> None:
        """Simulate an unavailable webcam; no physical camera is accessed."""
        with patch("factoryshield.video_stream.cv2.VideoCapture") as capture:
            capture.return_value.isOpened.return_value = False
            with self.assertRaisesRegex(RuntimeError, "Could not open camera"):
                VideoStream(0)
            capture.return_value.release.assert_called_once()

    def test_premature_file_failure(self) -> None:
        """Report a decode failure before the reported file length is reached."""
        with VideoStream(self.video_path) as stream:
            stream.read()
            stream.frame_count = 100
            for _ in range(11):
                stream.read()
            with self.assertRaisesRegex(RuntimeError, "stopped early"):
                stream.read()

    def test_unknown_file_metadata(self) -> None:
        """Accept missing metadata and treat failure after valid frames as EOF."""
        with patch("factoryshield.video_stream.cv2.VideoCapture") as capture:
            capture.return_value.get.return_value = float("nan")
            capture.return_value.read.side_effect = [
                (True, np.zeros((240, 320, 3), dtype=np.uint8)), (False, None)
            ]
            with VideoStream(self.video_path) as stream:
                self.assertIsNone(stream.source_fps)
                self.assertIsNone(stream.frame_count)
                self.assertIsNone(stream.width)
                stream.read()
                self.assertEqual((stream.width, stream.height), (320, 240))
                self.assertIsNone(stream.read())

    def test_empty_file_stream(self) -> None:
        """Reject a backend that opens a file but cannot decode its first frame."""
        with patch("factoryshield.video_stream.cv2.VideoCapture") as capture:
            capture.return_value.get.return_value = 0
            capture.return_value.read.return_value = (False, None)
            with self.assertRaisesRegex(RuntimeError, "no readable frames"):
                with VideoStream(self.video_path) as stream:
                    stream.read()

    def test_display_failure_releases_resources(self) -> None:
        """Simulate a GUI error and verify both capture and window cleanup."""
        with patch("factoryshield.cli.cv2.namedWindow", side_effect=cv2.error("GUI failure")):
            with patch("factoryshield.cli.cv2.destroyAllWindows") as destroy:
                with patch.object(VideoStream, "release", autospec=True,
                                  side_effect=VideoStream.release) as release:
                    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                        result = main(["--video", str(self.video_path)])
                    self.assertEqual(result, 1)
                    release.assert_called_once()
                    destroy.assert_called_once()

    def test_camera_read_failure(self) -> None:
        """Simulate a disconnected webcam and verify context cleanup."""
        with patch("factoryshield.video_stream.cv2.VideoCapture") as capture:
            capture.return_value.get.return_value = 0
            capture.return_value.read.return_value = (False, None)
            with self.assertRaisesRegex(RuntimeError, "stopped delivering"):
                with VideoStream(0) as stream:
                    self.assertIsNone(stream.frame_count)
                    stream.read()
            capture.return_value.release.assert_called_once()


if __name__ == "__main__":
    unittest.main()
