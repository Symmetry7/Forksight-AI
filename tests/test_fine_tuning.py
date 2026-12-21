"""Verify preparation-only model plans and metric extraction with no training/downloads."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from factoryshield.detection import DetectionResult
from factoryshield.evaluation import main as evaluation_main, measure_latency, summarize_accuracy
from factoryshield.fine_tuning import build_training_plan, execute_training, main


class FineTuningTests(unittest.TestCase):
    """Check explicit execution gates and identical nano/small hyperparameters."""

    def test_default_command_does_not_load_or_train(self) -> None:
        """Print the plan without loading a model, downloading data, or calling train."""
        output = io.StringIO()
        with patch("factoryshield.fine_tuning.load_model") as loader:
            with redirect_stdout(output):
                result = main(["--model", "yolo11n"])
        self.assertEqual(result, 0)
        self.assertFalse(json.loads(output.getvalue())["training_started"])
        loader.assert_not_called()

    def test_models_share_recipe(self) -> None:
        """Keep data splits, optimization, augmentation, and seeds identical across models."""
        nano = build_training_plan(Path("configs/fine_tuning.json"), "yolo11n")
        small = build_training_plan(Path("configs/fine_tuning.json"), "yolo11s")
        nano_parameters = dict(nano["parameters"])
        small_parameters = dict(small["parameters"])
        del nano_parameters["name"], small_parameters["name"]
        self.assertEqual(nano_parameters, small_parameters)
        self.assertFalse(nano_parameters["amp"])
        self.assertEqual(nano_parameters["workers"], 0)

    def test_blocked_plan_cannot_execute(self) -> None:
        """Stop before model initialization when the reviewed dataset is unavailable."""
        with patch("factoryshield.fine_tuning.load_model") as loader:
            with self.assertRaises(ValueError):
                execute_training({"blocked": ["dataset not reviewed"]})
        loader.assert_not_called()

    def test_evaluation_is_plan_only_by_default(self) -> None:
        """Describe evaluation outputs without requiring or fetching a checkpoint."""
        output = io.StringIO()
        with patch("factoryshield.evaluation.execute_evaluation") as evaluate:
            with redirect_stdout(output):
                result = evaluation_main(["--weights", "models/not-yet-trained.pt"])
        self.assertEqual(result, 0)
        self.assertFalse(json.loads(output.getvalue())["evaluation_started"])
        evaluate.assert_not_called()

    def test_metrics_do_not_impute_missing_classes(self) -> None:
        """Report requested metrics but leave unsupported class measurements null."""
        box = SimpleNamespace(ap_class_index=[0], mp=0.8, mr=0.7, map50=0.6, map=0.4,
                              class_result=MagicMock(return_value=(0.8, 0.7, 0.6, 0.4)))
        result = summarize_accuracy(SimpleNamespace(box=box))
        self.assertEqual(result["per_class"]["person"]["mAP50"], 0.6)
        self.assertIsNone(result["per_class"]["forklift"]["mAP50_95"])
        self.assertEqual(result["precision"], 0.8)
        json.dumps(result, allow_nan=False)

    def test_latency_excludes_warmup(self) -> None:
        """Exclude warm-up calls and image reads from the reported prediction samples."""
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "frame.png"
            self.assertTrue(cv2.imwrite(str(image), np.zeros((32, 32, 3), dtype=np.uint8)))
            detector = MagicMock()
            detector.detect.side_effect = [DetectionResult((), value) for value in (500, 400, 300, 10, 20)]
            result = measure_latency(detector, [image, image], warmup=3)
        self.assertEqual(detector.detect.call_count, 5)
        self.assertEqual(result["samples_ms"], [10, 20])
        self.assertEqual(result["mean_ms"], 15)


if __name__ == "__main__":
    unittest.main()
