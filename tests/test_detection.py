"""Test detection behavior without downloading weights or running a neural network."""

from types import SimpleNamespace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from factoryshield.detection import (
    Detection, Detector, ObjectDetector, YOLODetector, create_detector,
    draw_detections, resolve_device,
)


class ObjectDetectorTests(unittest.TestCase):
    """Use a fake YOLO model to verify filtering, timing, and rendering."""

    def setUp(self) -> None:
        """Provide a model with two target classes and an unrelated vehicle class."""
        self.model = MagicMock()
        self.model.task = "detect"
        self.model.names = {0: "person", 1: "forklift", 2: "truck", 3: "car"}
        loader = patch("factoryshield.detection.load_model", return_value=self.model)
        self.loader = loader.start()
        self.addCleanup(loader.stop)
        self.frame = np.zeros((240, 320, 3), dtype=np.uint8)

    def set_predictions(self, rows: list[list[float]]) -> None:
        """Make fake prediction tensors return the supplied six-column boxes."""
        boxes = MagicMock()
        boxes.data.cpu.return_value.numpy.return_value = np.array(rows).reshape(-1, 6)
        self.model.predict.return_value = [SimpleNamespace(boxes=boxes)]

    def test_zero_objects(self) -> None:
        """Return an empty collection and valid latency for a frame without objects."""
        self.set_predictions([])
        result = ObjectDetector().detect(self.frame)
        self.assertEqual(result.detections, ())
        self.assertGreaterEqual(result.inference_ms, 0)

    def test_multiple_objects_confidence_and_classes(self) -> None:
        """Keep only confident target detections without relabeling trucks as forklifts."""
        self.set_predictions([
            [10, 20, 50, 80, 0.9, 0], [60, 30, 150, 170, 0.8, 1],
            [30, 30, 70, 90, 0.4, 0], [100, 100, 180, 200, 0.95, 2],
            [120, 90, 200, 150, 0.99, 3],
        ])
        detector = ObjectDetector(confidence=0.6)
        result = detector.detect(self.frame)
        self.assertEqual([item.label for item in result.detections], ["pedestrian", "forklift"])
        self.assertEqual(result.detections[0].box, (10, 20, 50, 80))
        self.assertEqual(result.detections[1].confidence, 0.8)
        self.assertEqual(self.model.predict.call_args.kwargs["conf"], 0.6)
        self.assertEqual(self.model.predict.call_args.kwargs["classes"], [0, 1])

    def test_latency_is_separate_from_frame_rate(self) -> None:
        """Measure synchronous prediction duration in milliseconds using a controlled clock."""
        self.set_predictions([])
        detector = ObjectDetector()
        with patch("factoryshield.detection.perf_counter", side_effect=[10, 10.025]):
            result = detector.detect(self.frame)
        self.assertAlmostEqual(result.inference_ms, 25)

    def test_missing_forklift_support_is_exposed(self) -> None:
        """Expose COCO's person-only target support instead of claiming forklift capability."""
        self.model.names = {0: "person", 7: "truck"}
        detector = ObjectDetector()
        self.assertEqual(detector.supported_classes, ("pedestrian",))

    def test_custom_class_names(self) -> None:
        """Recognize explicit pedestrian/forklift labels independent of class indices."""
        self.model.names = ["background", "Pedestrian", " Forklift "]
        detector = ObjectDetector()
        self.assertEqual(detector.supported_classes, ("forklift", "pedestrian"))

    def test_unsupported_model_classes(self) -> None:
        """Reject a model that cannot identify either requested target class."""
        self.model.names = {0: "truck"}
        with self.assertRaisesRegex(ValueError, "no person"):
            ObjectDetector()

    def test_wrong_model_task(self) -> None:
        """Reject weights for tasks whose outputs are not axis-aligned detection boxes."""
        self.model.task = "segment"
        with self.assertRaisesRegex(RuntimeError, "object detection model"):
            ObjectDetector()

    def test_invalid_confidence(self) -> None:
        """Reject out-of-range and nonfinite confidence thresholds before loading weights."""
        for confidence in (-0.1, 1.1, float("nan"), float("inf")):
            with self.subTest(confidence=confidence):
                with self.assertRaises(ValueError):
                    ObjectDetector(confidence=confidence)
        self.loader.assert_not_called()

    def test_missing_custom_weights(self) -> None:
        """Report a missing custom checkpoint without silently selecting another model."""
        with self.assertRaises(FileNotFoundError):
            ObjectDetector("nonexistent-model-for-test.pt")
        self.loader.assert_not_called()

    def test_existing_custom_weights_and_worker_label(self) -> None:
        """Pass a local custom checkpoint unchanged and recognize its explicit worker label."""
        self.model.names = {4: "worker", 8: "forklift"}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "custom.pt"
            path.write_bytes(b"test placeholder; loader is mocked")
            detector = create_detector(str(path))
        self.loader.assert_called_once_with(str(path))
        self.assertEqual(detector.supported_classes, ("forklift", "pedestrian"))

    def test_model_load_failure(self) -> None:
        """Turn model loading errors into actionable application errors."""
        self.loader.side_effect = OSError("cannot load weights")
        with self.assertRaisesRegex(RuntimeError, "Could not load detection model"):
            ObjectDetector()

    def test_inference_failure(self) -> None:
        """Report inference failures without returning fabricated detections."""
        self.model.predict.side_effect = RuntimeError("device unavailable")
        with self.assertRaisesRegex(RuntimeError, "Object inference failed"):
            ObjectDetector().detect(self.frame)

    def test_invalid_frames(self) -> None:
        """Reject empty, grayscale, non-array, and non-byte inputs explicitly."""
        detector = ObjectDetector()
        for frame in (None, np.zeros((0, 0, 3), dtype=np.uint8),
                      np.zeros((10, 10), dtype=np.uint8), self.frame.astype(float)):
            with self.subTest(shape=getattr(frame, "shape", None)):
                with self.assertRaises(ValueError):
                    detector.detect(frame)
        self.model.predict.assert_not_called()

    def test_clipped_and_invalid_boxes(self) -> None:
        """Clip coordinates to the image and discard degenerate or nonfinite results."""
        self.set_predictions([
            [-10, -20, 400, 300, 0.8, 0], [50, 50, 10, 10, 0.9, 0],
            [0, 0, 30, 30, float("nan"), 0],
        ])
        result = ObjectDetector().detect(self.frame)
        self.assertEqual(len(result.detections), 1)
        self.assertEqual(result.detections[0].box, (0, 0, 319, 239))

    def test_model_is_loaded_only_once(self) -> None:
        """Reuse the same network across successive video frames."""
        self.set_predictions([])
        detector = ObjectDetector()
        detector.detect(self.frame)
        detector.detect(self.frame)
        self.loader.assert_called_once()
        self.assertEqual(self.model.predict.call_count, 2)

    def test_presets_implement_shared_interface(self) -> None:
        """Select nano or small through the factory without downloading either model."""
        for name in ("yolo11n", "yolo11s", "yolo11s.pt"):
            with self.subTest(model=name):
                detector = create_detector(name, image_size=320)
                self.assertIsInstance(detector, Detector)
                self.assertIsInstance(detector, YOLODetector)
                self.assertEqual(detector.image_size, 320)
        self.assertEqual(self.loader.call_args.args, ("yolo11s.pt",))

    def test_invalid_image_sizes(self) -> None:
        """Avoid backend auto-rounding by rejecting nonpositive or unaligned sizes."""
        for size in (0, -32, 321):
            with self.subTest(size=size), self.assertRaises(ValueError):
                ObjectDetector(image_size=size)

    def test_unavailable_gpu_does_not_fall_back(self) -> None:
        """Fail clearly when a GPU was requested but CUDA is unavailable."""
        torch = MagicMock()
        torch.cuda.is_available.return_value = False
        with patch.dict("sys.modules", {"torch": torch}):
            with self.assertRaisesRegex(RuntimeError, "unavailable"):
                ObjectDetector(device="0")
        self.loader.assert_not_called()

    def test_gpu_arguments_and_synchronization(self) -> None:
        """Pass a selected CUDA device and synchronize before/after even empty predictions."""
        torch = MagicMock()
        torch.cuda.is_available.return_value = True
        torch.cuda.device_count.return_value = 2
        self.set_predictions([])
        with patch.dict("sys.modules", {"torch": torch}):
            detector = ObjectDetector(device="1")
            detector.detect(self.frame)
        self.assertEqual(detector.device, "cuda:1")
        self.assertEqual(self.model.predict.call_args.kwargs["device"], "cuda:1")
        self.assertEqual(self.model.predict.call_args.kwargs["quantize"], "fp32")
        self.assertEqual(torch.cuda.synchronize.call_count, 2)

    def test_invalid_devices(self) -> None:
        """Reject malformed device names instead of selecting another backend silently."""
        for device in ("-1", "mps", "cuda:bad", "0,1"):
            with self.subTest(device=device), self.assertRaises(ValueError):
                resolve_device(device)

    def test_draw_zero_or_multiple_detections(self) -> None:
        """Preserve the source pixels while drawing boxes and confidence labels."""
        empty = draw_detections(self.frame, ())
        np.testing.assert_array_equal(empty, self.frame)
        detections = (Detection("pedestrian", 0.9, (10, 30, 50, 90)),
                      Detection("forklift", 0.8, (100, 80, 180, 160)))
        with patch("factoryshield.detection.cv2.putText", wraps=cv2.putText) as text:
            display = draw_detections(self.frame, detections)
        labels = [call.args[1] for call in text.call_args_list]
        self.assertIn("pedestrian 0.90", labels)
        self.assertIn("forklift 0.80", labels)
        self.assertTrue(np.any(display != self.frame))
        self.assertFalse(np.any(self.frame))


if __name__ == "__main__":
    unittest.main()
