"""Test cloud relocation and notebook authorization without a GPU, downloads or training."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from factoryshield.artifacts import file_sha256
from factoryshield.cloud_training import run_approved_training, stage_cloud_dataset
from factoryshield.dataset import image_fingerprints


class CloudTrainingTests(unittest.TestCase):
    """Create tiny reviewed fixture partitions and exercise only guarded staging code."""

    def setUp(self) -> None:
        """Build a portable three-split fixture with differing pixel/perceptual fingerprints."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.source = self.directory / "uploaded"
        self.destination = self.directory / "staged"
        self.source.mkdir()
        (self.source / "review.csv").write_text("fixture reviewed metadata", encoding="utf-8")
        (self.source / "ATTRIBUTION.txt").write_text("Synthetic unit-test fixture only", encoding="utf-8")
        generator = np.random.default_rng(42)
        files = []
        for split in ("train", "val", "test"):
            (self.source / "images" / split).mkdir(parents=True)
            (self.source / "labels" / split).mkdir(parents=True)
            image = self.source / "images" / split / "fixture.png"
            label = self.source / "labels" / split / "fixture.txt"
            self.assertTrue(cv2.imwrite(str(image), generator.integers(0, 256, (64, 64, 3), dtype=np.uint8)))
            label.write_text("0 0.25 0.5 0.25 0.5\n1 0.75 0.5 0.25 0.5\n", encoding="utf-8")
            pixels, perceptual = image_fingerprints(image)
            files.append({"image": image.relative_to(self.source).as_posix(),
                          "label": label.relative_to(self.source).as_posix(), "split": split,
                          "origin": "real", "group": split, "source_group": f"fixture-{split}",
                          "image_sha256": file_sha256(image), "label_sha256": file_sha256(label),
                          "pixels_sha256": pixels, "phash": perceptual})
        self.manifest = {"schema_version": 1, "names": ["person", "forklift"], "files": files,
                         "perceptual_distance": 6, "review_sha256": file_sha256(self.source / "review.csv")}
        self.data = {"path": "C:\\reviewed\\original", "names": ["person", "forklift"],
                     "train": "images/train", "val": "images/val", "test": "images/test"}
        (self.source / "data.yaml").write_text(json.dumps(self.data), encoding="utf-8")
        self.save_manifest()

    def save_manifest(self) -> str:
        """Pin deliberately altered synthetic fixture metadata for a single validation case."""
        path = self.source / "manifest.json"
        path.write_text(json.dumps(self.manifest), encoding="utf-8")
        self.digest = file_sha256(path)
        return self.digest

    def test_staging_preserves_original_and_relocates_only_yaml(self) -> None:
        """Validate a new cloud copy without editing uploaded data or changing manifest identity."""
        original = (self.source / "data.yaml").read_bytes()
        path = stage_cloud_dataset(self.source, self.destination, self.digest)
        self.assertEqual((self.source / "data.yaml").read_bytes(), original)
        self.assertEqual(file_sha256(self.destination / "manifest.json"), self.digest)
        self.assertEqual(json.loads(path.read_text())["path"], str(self.destination.resolve()))
        self.assertTrue((self.destination / "cloud_relocation.json").is_file())

    def test_wrong_identity_and_existing_destination_fail(self) -> None:
        """Stop before copying unapproved data or overwriting an existing staged version."""
        with self.assertRaises(ValueError):
            stage_cloud_dataset(self.source, self.destination, "wrong")
        self.destination.mkdir()
        with self.assertRaises(ValueError):
            stage_cloud_dataset(self.source, self.destination, self.digest)

    def test_related_source_groups_cannot_cross_splits(self) -> None:
        """Reject video/scene leakage even when separate component IDs claim otherwise."""
        self.manifest["files"][1]["source_group"] = self.manifest["files"][0]["source_group"]
        self.save_manifest()
        with self.assertRaises(ValueError):
            stage_cloud_dataset(self.source, self.destination, self.digest)
        self.assertFalse(self.destination.exists())

    def test_unknown_provenance_or_download_hooks_fail(self) -> None:
        """Do not promote unknown source images or a foreign auto-downloading dataset YAML."""
        self.manifest["files"][0]["origin"] = "unknown"
        self.save_manifest()
        with self.assertRaises(ValueError):
            stage_cloud_dataset(self.source, self.destination, self.digest)
        self.manifest["files"][0]["origin"] = "real"
        self.save_manifest()
        self.data["download"] = "https://example.invalid/large.zip"
        (self.source / "data.yaml").write_text(json.dumps(self.data), encoding="utf-8")
        with self.assertRaises(ValueError):
            stage_cloud_dataset(self.source, self.destination, self.digest)

    def test_training_needs_both_approvals_and_nano_cuda_plan(self) -> None:
        """Exercise authorization wiring with a mocked executor, never a real model."""
        plan = {"model": "yolo11n", "parameters": {"device": "cuda:0"}}
        with patch("factoryshield.cloud_training.execute_training") as execute:
            with self.assertRaises(PermissionError):
                run_approved_training(plan, "", True)
            with self.assertRaises(PermissionError):
                run_approved_training(plan, "APPROVED_FACTORYSHIELD_YOLO11N_TRAINING", False)
            with self.assertRaises(ValueError):
                run_approved_training({**plan, "model": "yolo11s"}, "APPROVED_FACTORYSHIELD_YOLO11N_TRAINING", True)
            execute.assert_not_called()
            run_approved_training(plan, "APPROVED_FACTORYSHIELD_YOLO11N_TRAINING", True)
            execute.assert_called_once_with(plan)

    def test_notebook_default_run_all_is_nonexecuting(self) -> None:
        """Compile and run every code cell with default gates; no install, copy, train or export runs."""
        notebook = json.loads(Path("notebooks/factoryshield_yolo11n_colab.ipynb").read_text(encoding="utf-8"))
        namespace = {}
        with patch("subprocess.run") as run, patch("shutil.copytree") as copy, redirect_stdout(io.StringIO()):
            for cell in notebook["cells"]:
                if cell["cell_type"] == "code":
                    self.assertIsNone(cell["execution_count"])
                    self.assertEqual(cell["outputs"], [])
                    exec(compile("".join(cell["source"]), cell["id"], "exec"), namespace)
        run.assert_not_called()
        copy.assert_not_called()
        self.assertEqual(namespace["TRAINING_APPROVAL"], "")
        self.assertFalse(namespace["QUALITY_APPROVED"])


if __name__ == "__main__":
    unittest.main()
