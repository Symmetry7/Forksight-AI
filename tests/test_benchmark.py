"""Test benchmark accounting and orchestration without network or neural-network weights."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from factoryshield.benchmark import create_synthetic_video, file_sha256, main, run_benchmark
from factoryshield.detection import DetectionResult
from factoryshield.tracking import TrackerConfig, TrackingResult


class BenchmarkTests(unittest.TestCase):
    """Use real synthetic video decoding and a fake detector/runtime."""

    def setUp(self) -> None:
        """Create a tiny local video and placeholder checkpoint for reproducibility tests."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.video = self.directory / "synthetic.avi"
        self.model = self.directory / "custom.pt"
        self.model.write_bytes(b"placeholder, never loaded as a model")
        create_synthetic_video(self.video, 4)

    def test_warmup_is_excluded_and_frame_budget_is_obeyed(self) -> None:
        """Warm up twice but report exactly three measured frames with separate metrics."""
        detector = MagicMock()
        detector.device = "cpu"
        detector.supported_classes = ("pedestrian",)
        detector.detect.return_value = DetectionResult((), 12.0)
        torch = MagicMock()
        torch.cuda.is_available.return_value = False
        torch.version.cuda = None
        with patch.dict("sys.modules", {"torch": torch}), patch("factoryshield.benchmark.disable_external_logging"):
            with patch("factoryshield.benchmark.create_detector", return_value=detector):
                with patch("factoryshield.benchmark.version", return_value="test"):
                    result = run_benchmark(str(self.model), self.video, warmup=2, max_frames=3)
        self.assertEqual(detector.detect.call_count, 5)
        self.assertEqual(result["pipeline"]["completed_frames"], 3)
        self.assertEqual(len(result["samples"]), 3)
        self.assertEqual(result["inference_ms"]["mean"], 12)
        self.assertEqual(result["missing_targets"], ["forklift"])
        self.assertGreater(result["pipeline"]["end_to_end_fps"], 0)
        self.assertEqual(result["model_sha256"], file_sha256(self.model))
        self.assertEqual(result["video_sha256"], file_sha256(self.video))
        self.assertEqual(torch.set_num_threads.call_count, 2)
        json.dumps(result, allow_nan=False)

    def test_missing_weights_fail_without_network(self) -> None:
        """Require local model files unless pretrained downloads are explicitly enabled."""
        with patch("factoryshield.benchmark.subprocess.run") as worker:
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                main(["--models", str(self.directory / "missing.pt")])
        self.assertEqual(error.exception.code, 2)
        worker.assert_not_called()

    def test_tracking_pipeline_resets_after_warmup_and_reports_separate_latency(self) -> None:
        """Include tracker calls/trails in measured frames but reset identities after excluded initialization."""
        detector = MagicMock(device="cpu", supported_classes=("pedestrian", "forklift"))
        detector.detect.return_value = DetectionResult((), 12)
        tracker = MagicMock()
        tracker.config = TrackerConfig()
        tracker.update.return_value = TrackingResult((), (), (), 2)
        torch = MagicMock()
        torch.cuda.is_available.return_value = False
        torch.version.cuda = None
        with patch.dict("sys.modules", {"torch": torch}), \
                patch("factoryshield.benchmark.disable_external_logging"), \
                patch("factoryshield.benchmark.version", return_value="test"), \
                patch("factoryshield.benchmark.create_detector", return_value=detector), \
                patch("factoryshield.benchmark.create_tracker", return_value=tracker):
            result = run_benchmark(str(self.model), self.video, warmup=2, max_frames=3, tracker_name="bytetrack")
        tracker.reset.assert_called_once()
        self.assertEqual(tracker.update.call_count, 5)
        self.assertEqual(result["tracking_ms"]["mean"], 2)
        self.assertEqual(result["tracker"], "bytetrack")
        self.assertEqual(len(result["detections_sha256"]), 64)
        self.assertEqual(result["pipeline"]["completed_frames"], 3)

    def test_invalid_counts(self) -> None:
        """Reject invalid benchmark conditions before generating data or loading models."""
        for option, value in (("--warmup", "0"), ("--warmup", "-1"), ("--repeats", "0"),
                              ("--max-frames", "0"), ("--threads", "0"),
                              ("--image-size", "321"), ("--confidence", "nan")):
            with self.subTest(option=option), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    main([option, value])

    def test_window_skip_uses_local_tracking_numbers_and_custom_config(self) -> None:
        """Skip decoding outside timing and start measured tracker IDs at local frame one, preserving source PTS."""
        detector = MagicMock(device="cpu", supported_classes=("pedestrian", "forklift"))
        detector.detect.return_value = DetectionResult((), 12)
        tracker = MagicMock(config=TrackerConfig(high_confidence=0.15, new_track_confidence=0.2))
        tracker.update.return_value = TrackingResult((), (), (), 2)
        torch = MagicMock()
        torch.cuda.is_available.return_value = False
        torch.version.cuda = None
        with patch.dict("sys.modules", {"torch": torch}), \
                patch("factoryshield.benchmark.disable_external_logging"), \
                patch("factoryshield.benchmark.version", return_value="test"), \
                patch("factoryshield.benchmark.create_detector", return_value=detector), \
                patch("factoryshield.benchmark.create_tracker", return_value=tracker) as factory:
            result = run_benchmark(str(self.model), self.video, warmup=1, max_frames=2,
                                   tracker_name="bytetrack", tracker_config=tracker.config, start_frame=2)
        factory.assert_called_once_with("bytetrack", tracker.config)
        self.assertEqual(detector.detect.call_count, 3)
        self.assertEqual(result["samples"][0]["frame"], 3)
        self.assertEqual(tracker.update.call_args_list[-2].args[1:], (1, 0.2))
        self.assertEqual(tracker.update.call_args_list[-1].args[1:], (2, 0.3))

    def test_negative_start_rejected(self) -> None:
        """Reject invalid window offsets before loading a model or attempting video decoding."""
        with self.assertRaises(ValueError):
            run_benchmark(str(self.model), self.video, start_frame=-1)

    def test_each_repeat_runs_in_a_fresh_process(self) -> None:
        """Write independent worker outputs and retain explicit failures in the report."""
        output = self.directory / "report.json"

        def fake_worker(command, **kwargs):
            """Emulate successful JSON output once, then an unavailable GPU error."""
            path = Path(command[command.index("--worker-output") + 1])
            device = command[command.index("--devices") + 1]
            if device == "cuda:0":
                return SimpleNamespace(returncode=1, stderr="CUDA unavailable", stdout="")
            path.write_text(json.dumps({"status": "ok", "pipeline": {"end_to_end_fps": 10},
                                        "inference_ms": {"median": 20}}), encoding="utf-8")
            self.assertEqual(kwargs["env"]["OMP_NUM_THREADS"], "1")
            return SimpleNamespace(returncode=0, stderr="", stdout="")

        with patch("factoryshield.benchmark.subprocess.run", side_effect=fake_worker) as worker:
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                result = main(["--models", str(self.model), "--devices", "cpu", "cuda:0",
                               "--video", str(self.video), "--repeats", "2", "--output", str(output)])
        self.assertEqual(worker.call_count, 4)
        self.assertEqual(result, 1)
        report = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(len(report["results"]), 4)
        self.assertEqual(report["results"][-1]["status"], "error")
        self.assertEqual(report["results"][-1]["error"], "CUDA unavailable")


if __name__ == "__main__":
    unittest.main()
