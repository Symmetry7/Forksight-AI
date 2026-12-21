"""Check result imports with generated tiny ZIPs; never download or deserialize weights."""

import csv
import io
import json
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import MagicMock, patch
from zipfile import BadZipFile, ZipFile, ZipInfo

import cv2
import numpy as np

from factoryshield.training_results import (
    RESULT_FILES, analyze_history, bytes_sha256, import_results, read_result_archive, verify_results,
)


class TrainingResultsTests(unittest.TestCase):
    """Use fake checkpoint bytes and self-contained metadata to test verification before filesystem changes."""

    def setUp(self) -> None:
        """Construct a complete two-class, 30-epoch export fixture and local evidence pins."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.members = {name: b"fixture evidence" for name in RESULT_FILES}
        self.members["best.pt"] = b"fake trained checkpoint, never deserialize"
        self.members["last.pt"] = b"fake last checkpoint, never deserialize"
        for name in ("dataset_changes.json", "dataset_exclusions.json"):
            self.members[name] = b"{}"
        recipe_path = Path("configs/phase2e_baseline.json")
        self.members["training_recipe.json"] = recipe_path.read_bytes()
        recipe = json.loads(self.members["training_recipe.json"])
        support = {name: bytes_sha256(self.members["dataset_" + name])
                   for name in ("changes.json", "exclusions.json", "ATTRIBUTION.txt", "LICENSE.txt")}
        manifest = {"names": ["person", "forklift"], "split_images": {"train": 2, "val": 1},
                    "split_instances": {"val": {"person": 2, "forklift": 1}}, "support_sha256": support}
        self.put_json("dataset_manifest.json", manifest)
        best_hash = bytes_sha256(self.members["best.pt"])
        self.put_json("inference_manifest.json", {"weights": "best.pt", "best_sha256": best_hash,
                      "names": ["person", "forklift"], "image_size": 640, "preliminary": True,
                      "independent_test_metrics": None})
        values = {"precision": 0.8, "recall": 0.7, "mAP50": 0.75, "mAP50_95": 0.5}
        self.put_json("metrics.json", {"preliminary": True, "independent_test_available": False,
                      "provenance": "unknown", "split": "publisher_val_after_quarantine",
                      "weights_sha256": best_hash, "validation_confidence_floor": 0.001, "NMS_iou": 0.7,
                      "accuracy": {**values, "per_class": {name: values for name in ("person", "forklift")}},
                      "confusion_matrix": {"counts": [[2, 0, 1], [0, 1, 0], [0, 0, 0]],
                                           "rows": "predicted", "columns": "true",
                                           "labels": ["person", "forklift", "background"],
                                           "confidence": 0.001, "matching_iou": 0.5}})
        self.put_json("experiment.json", {"recipe_sha256": bytes_sha256(self.members["training_recipe.json"]),
                      "dataset_manifest_sha256": bytes_sha256(self.members["dataset_manifest.json"]),
                      "pretrained_sha256": recipe["pretrained_sha256"], "parameters": recipe["parameters"],
                      "split_images": manifest["split_images"], "hardware": {"gpu_name": "fixture"}})
        self.put_json("environment.json", {"ultralytics": "fixture"})
        self.members["per_class_metrics.csv"] = ("class,precision,recall,mAP50,mAP50_95\n"
                                                 "person,0.8,0.7,0.75,0.5\nforklift,0.8,0.7,0.75,0.5\n").encode()
        history = io.StringIO()
        fields = ["epoch", "time", "metrics/mAP50-95(B)"] + [
            f"{split}/{loss}_loss" for split in ("train", "val") for loss in ("box", "cls", "dfl")]
        writer = csv.DictWriter(history, fieldnames=fields)
        writer.writeheader()
        for epoch in range(1, 31):
            writer.writerow({key: epoch if key in ("epoch", "time") else 1 / epoch for key in fields})
        self.members["results.csv"] = history.getvalue().encode()
        encoded = cv2.imencode(".png", np.zeros((20, 20, 3), np.uint8))[1].tobytes()
        for name in ("confusion_matrix.png", "loss_curves.png"):
            self.members[name] = encoded
        self.manifest = self.root / "manifest.json"
        self.manifest.write_bytes(self.members["dataset_manifest.json"])
        self.recipe = self.root / "recipe.json"
        self.recipe.write_bytes(self.members["training_recipe.json"])
        self.output = self.root / "results"
        self.model = self.root / "models/custom.pt"

    def put_json(self, name: str, value: dict) -> None:
        """Serialize one synthetic fixture member, allowing deliberate corruption in negative tests."""
        self.members[name] = json.dumps(value).encode()

    def archive(self) -> Path:
        """Write the current fixture members into a fresh flat, uncompressed test archive."""
        path = self.root / "results.zip"
        with ZipFile(path, "w") as archive:
            for name, payload in self.members.items():
                archive.writestr(name, payload)
        return path

    def verify(self) -> dict:
        """Verify fixture metadata without invoking a neural network or checkpoint loader."""
        return verify_results(self.members, self.manifest, self.recipe)

    def test_complete_import_copies_verified_weights_without_loading(self) -> None:
        """Install the exact bytes and retain all evidence without ever loading pickle data."""
        with patch("factoryshield.detection.load_model") as loader:
            report = import_results(self.archive(), self.output, self.model, self.manifest, self.recipe)
        loader.assert_not_called()
        self.assertEqual(report["status"], "verified_and_integrated")
        self.assertEqual(self.model.read_bytes(), self.members["best.pt"])
        self.assertEqual(len(report["member_sha256"]), 16)
        self.assertTrue((self.output / "verification.json").is_file())
        metadata = json.loads(self.model.with_suffix(".json").read_text())
        self.assertTrue(metadata["preliminary"])
        self.assertEqual(metadata["names"], ["person", "forklift"])

    def test_changed_checkpoint_rejected_before_writing(self) -> None:
        """Reject a model digest mismatch with no extraction or integration side effects."""
        self.members["best.pt"] += b"tamper"
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            import_results(self.archive(), self.output, self.model, self.manifest, self.recipe)
        self.assertFalse(self.output.exists())
        self.assertFalse(self.model.exists())

    def test_wrong_archive_checksum(self) -> None:
        """Require an explicitly supplied ZIP digest to agree before reading checkpoint members."""
        with self.assertRaisesRegex(ValueError, "checksum"):
            import_results(self.archive(), self.output, self.model, self.manifest, self.recipe, "0" * 64)

    def test_local_evidence_and_recipe_are_required(self) -> None:
        """Reject modified local pins rather than trusting only the archive's own metadata."""
        for path in (self.manifest, self.recipe):
            original = path.read_bytes()
            path.write_bytes(original + b" ")
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.verify()
            path.write_bytes(original)

    def test_recipe_parameter_change(self) -> None:
        """Detect a training experiment that differs from the approved seed or other parameters."""
        experiment = json.loads(self.members["experiment.json"])
        experiment["parameters"]["seed"] = 0
        self.put_json("experiment.json", experiment)
        with self.assertRaisesRegex(ValueError, "Experiment"):
            self.verify()

    def test_annotation_evidence_change(self) -> None:
        """Bind exported corrections and attribution to the local manifest support hashes."""
        self.members["dataset_changes.json"] = b'{"unverified": true}'
        with self.assertRaisesRegex(ValueError, "evidence"):
            self.verify()

    def test_nonfinite_metrics_and_missing_class(self) -> None:
        """Reject nonfinite measurements and incomplete per-class reports instead of guessing metrics."""
        original = self.members["metrics.json"]
        metrics = json.loads(original)
        metrics["accuracy"]["per_class"]["forklift"]["recall"] = float("nan")
        self.put_json("metrics.json", metrics)
        with self.assertRaisesRegex(ValueError, "finite"):
            self.verify()
        metrics = json.loads(original)
        del metrics["accuracy"]["per_class"]["forklift"]
        self.put_json("metrics.json", metrics)
        with self.assertRaisesRegex(ValueError, "separate"):
            self.verify()

    def test_csv_disagreement(self) -> None:
        """Cross-check separately exported CSV values rather than accepting inconsistent summaries."""
        self.members["per_class_metrics.csv"] = self.members["per_class_metrics.csv"].replace(b"0.8", b"0.9")
        with self.assertRaisesRegex(ValueError, "CSV disagrees"):
            self.verify()

    def test_confusion_orientation_and_counts(self) -> None:
        """Require predicted rows, true columns and the actual validation annotation totals."""
        original = self.members["metrics.json"]
        for key, value in (("rows", "true"), ("counts", [[1, 0, 1], [0, 1, 0], [0, 0, 0]])):
            metrics = json.loads(original)
            metrics["confusion_matrix"][key] = value
            self.put_json("metrics.json", metrics)
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.verify()

    def test_corrupt_chart_and_incomplete_history(self) -> None:
        """Decode chart files and require all epochs rather than accepting file existence alone."""
        original = self.members["loss_curves.png"]
        self.members["loss_curves.png"] = b"not PNG"
        with self.assertRaisesRegex(ValueError, "Corrupted chart"):
            self.verify()
        self.members["loss_curves.png"] = original
        self.members["results.csv"] = b"\n".join(self.members["results.csv"].splitlines()[:-1])
        with self.assertRaisesRegex(ValueError, "history"):
            self.verify()

    def test_nonfinite_loss_history(self) -> None:
        """Reject NaN losses before generating a success report."""
        payload = self.members["results.csv"].replace(b"1.0", b"nan", 1)
        with self.assertRaises(ValueError):
            analyze_history(payload, 30)

    def test_paths_extra_members_duplicates_and_symlinks(self) -> None:
        """Reject traversal, unexpected files, duplicate entries and symbolic links in the ZIP."""
        for name in ("../escape.pt", "nested/best.pt", "best.pt"):
            archive = self.archive()
            with ZipFile(archive, "a") as target:
                if name == "best.pt":
                    import warnings

                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", UserWarning)
                        target.writestr(name, b"duplicate")
                else:
                    target.writestr(name, b"unexpected")
            with self.subTest(name=name), self.assertRaises(ValueError):
                read_result_archive(archive)
        archive = self.root / "link.zip"
        with ZipFile(archive, "w") as target:
            for name, payload in self.members.items():
                entry = ZipInfo(name)
                entry.create_system = 3
                entry.external_attr = (stat.S_IFLNK | 0o777) << 16 if name == "best.pt" else 0
                target.writestr(entry, payload)
        with self.assertRaisesRegex(ValueError, "Unsafe"):
            read_result_archive(archive)

    def test_crc_corruption(self) -> None:
        """Detect corrupt compressed/member bytes using the ZIP reader's CRC verification."""
        archive = self.archive()
        archive.write_bytes(archive.read_bytes().replace(self.members["best.pt"], b"X" * len(self.members["best.pt"]), 1))
        with self.assertRaises(BadZipFile):
            read_result_archive(archive)

    def test_existing_artifacts_not_overwritten(self) -> None:
        """Preserve existing model or results files, even when incoming checkpoints are identical."""
        archive = self.archive()
        self.output.mkdir()
        with self.assertRaises(FileExistsError):
            import_results(archive, self.output, self.model, self.manifest, self.recipe)
        self.assertEqual(list(self.output.iterdir()), [])

    def test_model_cannot_overlap_export_evidence(self) -> None:
        """Reject integration paths inside extracted results before creating any files."""
        with self.assertRaisesRegex(ValueError, "outside"):
            import_results(self.archive(), self.output, self.output / "best.pt", self.manifest, self.recipe)
        self.assertFalse(self.output.exists())

    def test_archive_size_bounds_before_reading(self) -> None:
        """Reject excessive member or aggregate sizes before decompressing payloads."""
        entries = [ZipInfo(name) for name in RESULT_FILES]
        archive = MagicMock()
        archive.infolist.return_value = entries
        for size in (9 * 1024 ** 2, 65 * 1024 ** 2):
            for entry in entries:
                entry.file_size = size if size < 64 * 1024 ** 2 else 1
            if size > 64 * 1024 ** 2:
                entries[0].file_size = size
            with patch("factoryshield.training_results.ZipFile") as reader:
                reader.return_value.__enter__.return_value = archive
                with self.subTest(size=size), self.assertRaises(ValueError):
                    read_result_archive(self.root / "not_read.zip")
        archive.read.assert_not_called()


if __name__ == "__main__":
    unittest.main()
