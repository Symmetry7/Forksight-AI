"""Exercise dataset preparation using tiny generated local images, never public data."""

import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import zipfile

import cv2
import numpy as np

from factoryshield.artifacts import file_sha256
from factoryshield.dataset import (
    assign_splits, group_and_deduplicate, prepare_dataset, read_config,
    read_labels, read_review, scan_source, validate_prepared, write_inventory,
)
from factoryshield.detection import DetectionResult
from factoryshield.evaluation import execute_evaluation
from factoryshield.fine_tuning import build_training_plan, execute_training


class DatasetPreparationTests(unittest.TestCase):
    """Check mapping, review gates, duplicate handling, grouped splits, and integrity."""

    def setUp(self) -> None:
        """Create ten random test images with two target boxes and an ignored PPE box."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.root = self.directory / "source"
        for split in ("train", "val"):
            (self.root / "images" / split).mkdir(parents=True)
            (self.root / "labels" / split).mkdir(parents=True)
        generator = np.random.default_rng(42)
        self.images = []
        for index in range(10):
            split = "train" if index < 5 else "val"
            path = self.root / "images" / split / f"image{index}.png"
            self.assertTrue(cv2.imwrite(str(path), generator.integers(0, 256, (64, 64, 3), dtype=np.uint8)))
            label = self.root / "labels" / split / path.with_suffix(".txt").name
            label.write_text("5 0.3 0.4 0.2 0.4\n10 0.7 0.6 0.3 0.3\n0 0.3 0.3 0.1 0.1\n", encoding="utf-8")
            self.images.append(path)
        archive = self.directory / "test-fixture.zip"
        with zipfile.ZipFile(archive, "w") as output:
            for path in sorted(self.root.rglob("*")):
                if path.is_file():
                    output.write(path, "source/" + path.relative_to(self.root).as_posix())
        self.config_path = self.directory / "recipe.json"
        recipe = json.loads(Path("configs/dataset_preparation.json").read_text(encoding="utf-8"))
        recipe.update({"root": str(self.root), "output": str(self.directory / "prepared"),
                       "archive": str(archive), "archive_sha256": file_sha256(archive),
                       "expected_images": 10})
        self.config_path.write_text(json.dumps(recipe), encoding="utf-8")
        self.config = read_config(self.config_path)
        self.review = self.directory / "review.csv"

    def refresh_archive(self) -> None:
        """Bind deliberately modified fixture bytes to a new local test archive identity."""
        with zipfile.ZipFile(self.config["archive"], "w") as output:
            for path in sorted(self.root.rglob("*")):
                if path.is_file():
                    output.write(path, "source/" + path.relative_to(self.root).as_posix())
        self.config["archive_sha256"] = file_sha256(self.config["archive"])

    def complete_review(self) -> list[dict]:
        """Fill fixture provenance and annotation-review fields without claiming real data review."""
        write_inventory(self.config, self.review)
        with self.review.open(newline="", encoding="utf-8") as source:
            rows = list(csv.DictReader(source))
        for index, row in enumerate(rows):
            row.update({"group_id": f"fixture-scene-{index}", "origin": "real", "reviewed": "true"})
        rows[-1]["origin"] = "synthetic"
        self.save_review(rows)
        return rows

    def save_review(self, rows: list[dict]) -> None:
        """Write controlled review metadata for one test case."""
        with self.review.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=["image", "group_id", "origin", "reviewed"])
            writer.writeheader()
            writer.writerows(rows)

    def test_two_class_output_and_integrity(self) -> None:
        """Map Person 5/forklift 10 to 0/1, ignore PPE, and verify the full prepared dataset."""
        self.complete_review()
        manifest = prepare_dataset(self.config, self.review)
        output = self.config["output"]
        validated = validate_prepared(output / "data.yaml")
        self.assertEqual(validated["names"], ["person", "forklift"])
        self.assertEqual(sum(manifest["split_images"].values()), 10)
        self.assertEqual(manifest["source_instances"]["helmet"], 10)
        self.assertTrue((output / "ATTRIBUTION.txt").is_file())
        for record in manifest["files"]:
            boxes, _ = read_labels(output / record["label"], ["person", "forklift"])
            self.assertEqual([box[0] for box in boxes], [0, 1])
        for split in ("val", "test"):
            self.assertTrue(all(record["origin"] == "real" for record in manifest["files"]
                                if record["split"] == split))

    def test_review_is_mandatory(self) -> None:
        """Reject a generated CSV until every image has provenance and a label review."""
        write_inventory(self.config, self.review)
        with self.assertRaisesRegex(ValueError, "review"):
            prepare_dataset(self.config, self.review)
        self.assertFalse(self.config["output"].exists())

    def test_exact_duplicates_are_removed(self) -> None:
        """Remove identical decoded images even if they originally belonged to different splits."""
        self.images[-1].write_bytes(self.images[0].read_bytes())
        self.refresh_archive()
        self.complete_review()
        manifest = prepare_dataset(self.config, self.review)
        self.assertEqual(len(manifest["dropped_exact_duplicates"]), 1)
        self.assertEqual(sum(manifest["split_images"].values()), 9)
        validate_prepared(self.config["output"] / "data.yaml")

    def test_conflicting_duplicate_annotations_fail(self) -> None:
        """Stop rather than arbitrarily selecting one of two conflicting target annotations."""
        self.images[-1].write_bytes(self.images[0].read_bytes())
        label = self.root / "labels" / "val" / self.images[-1].with_suffix(".txt").name
        label.write_text("5 0.3 0.4 0.2 0.4\n", encoding="utf-8")
        self.refresh_archive()
        self.complete_review()
        with self.assertRaisesRegex(ValueError, "conflicting"):
            prepare_dataset(self.config, self.review)

    def test_mixed_source_group_is_train_only(self) -> None:
        """Keep related real/generated images together and out of held-out splits."""
        rows = self.complete_review()
        rows[0]["group_id"] = rows[-1]["group_id"]
        self.save_review(rows)
        manifest = prepare_dataset(self.config, self.review)
        selected = {rows[0]["image"], rows[-1]["image"]}
        self.assertEqual({record["split"] for record in manifest["files"]
                          if record["source_image"] in selected}, {"train"})

    def test_near_duplicates_merge_transitively(self) -> None:
        """Keep a chain of related images in one component even when endpoints differ."""
        records = [{"source_image": str(index), "pixels_sha256": str(index),
                    "labels": [], "phash": phash} for index, phash in enumerate((0, 1, 3))]
        metadata = {str(index): {"group_id": str(index), "origin": "real"} for index in range(3)}
        components, dropped = group_and_deduplicate(records, metadata, 1)
        self.assertEqual(len(components), 1)
        self.assertEqual(len(next(iter(components.values()))["records"]), 3)
        self.assertEqual(dropped, [])

    def test_group_assignment_is_reproducible(self) -> None:
        """Reproduce group partitions with the same metadata and seed."""
        self.complete_review()
        records, _ = scan_source(self.config)
        metadata = read_review(self.review, records)
        groups, _ = group_and_deduplicate(records, metadata, 6)
        first = assign_splits(groups, self.config["real_split_ratios"], 42)
        self.assertEqual(first, assign_splits(groups, self.config["real_split_ratios"], 42))

    def test_insufficient_real_groups_fail(self) -> None:
        """Refuse to fabricate independent holdouts from a single source scene."""
        rows = self.complete_review()
        for row in rows:
            row["group_id"] = "one-scene"
        self.save_review(rows)
        with self.assertRaisesRegex(ValueError, "lacks a target class"):
            prepare_dataset(self.config, self.review)

    def test_archive_identity_is_pinned(self) -> None:
        """Reject replaced archives before trusting class IDs or copying images."""
        self.config["archive_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "checksum"):
            scan_source(self.config)

    def test_extracted_files_must_match_the_archive(self) -> None:
        """Prevent a correct ZIP beside an unrelated or edited extracted dataset from passing."""
        self.images[0].write_bytes(self.images[1].read_bytes())
        with self.assertRaisesRegex(ValueError, "differs from the pinned archive"):
            scan_source(self.config)

    def test_invalid_or_missing_labels_fail(self) -> None:
        """Reject NaN, out-of-range boxes/classes, and absent annotation files."""
        label = self.directory / "invalid.txt"
        for text in ("0 nan 0.5 0.1 0.1", "0 0.9 0.5 0.8 0.2", "2 0.5 0.5 0.1 0.1"):
            label.write_text(text, encoding="utf-8")
            with self.subTest(text=text), self.assertRaises(ValueError):
                read_labels(label, ["person", "forklift"])
        with self.assertRaises(FileNotFoundError):
            read_labels(self.directory / "missing.txt", ["person", "forklift"])

    def test_modified_output_and_download_hooks_fail(self) -> None:
        """Prevent silent annotation edits or foreign auto-downloading dataset YAML files."""
        self.complete_review()
        manifest = prepare_dataset(self.config, self.review)
        data = self.config["output"] / "data.yaml"
        content = json.loads(data.read_text(encoding="utf-8"))
        content["download"] = "https://example.invalid/large-data.zip"
        data.write_text(json.dumps(content), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "download hooks"):
            validate_prepared(data)
        del content["download"]
        data.write_text(json.dumps(content), encoding="utf-8")
        label = self.config["output"] / manifest["files"][0]["label"]
        label.write_text("", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "changed"):
            validate_prepared(data)

    def test_existing_outputs_are_not_overwritten(self) -> None:
        """Protect provenance-review files and previously prepared dataset versions."""
        self.complete_review()
        with self.assertRaises(FileExistsError):
            write_inventory(self.config, self.review)
        prepare_dataset(self.config, self.review)
        with self.assertRaises(FileExistsError):
            prepare_dataset(self.config, self.review)

    def test_mock_training_uses_locked_dataset_and_records_provenance(self) -> None:
        """Exercise the execution wiring with a fake model; no real training takes place."""
        self.complete_review()
        prepare_dataset(self.config, self.review)
        weights = self.directory / "yolo11n.pt"
        weights.write_bytes(b"fake weights never loaded")
        recipe = json.loads(Path("configs/fine_tuning.json").read_text(encoding="utf-8"))
        recipe.update({"data": str(self.config["output"] / "data.yaml"),
                       "weights_root": str(self.directory), "device": "cpu",
                       "project": str(self.directory / "training")})
        recipe_path = self.directory / "training.json"
        recipe_path.write_text(json.dumps(recipe), encoding="utf-8")
        plan = build_training_plan(recipe_path, "yolo11n")
        with patch("factoryshield.fine_tuning.configure_runtime"):
            with patch("factoryshield.fine_tuning.load_model") as loader:
                loader.return_value.task = "detect"
                execute_training(plan)
                parameters = loader.return_value.train.call_args.kwargs
                self.assertEqual(parameters["data"], str(self.config["output"] / "data.yaml"))
                self.assertEqual(parameters["seed"], 42)
                self.assertFalse(parameters["amp"])
                self.assertEqual(parameters["workers"], 0)
                loader.return_value.train.assert_called_once()
                with self.assertRaises(FileExistsError):
                    execute_training(plan)
        record = self.directory / "training" / "yolo11n_seed42" / "factoryshield_experiment.json"
        self.assertEqual(json.loads(record.read_text(encoding="utf-8"))["dataset_manifest_sha256"],
                         plan["dataset_manifest_sha256"])

    def test_mock_evaluation_uses_target_mapping_and_reports_each_class(self) -> None:
        """Exercise accuracy/latency report plumbing with mocked predictions and validation."""
        self.complete_review()
        prepare_dataset(self.config, self.review)
        weights = self.directory / "custom.pt"
        weights.write_bytes(b"fake weights never loaded")
        box = MagicMock()
        box.mp, box.mr, box.map50, box.map = 0.8, 0.7, 0.6, 0.4
        box.ap_class_index = [0, 1]
        box.class_result.return_value = (0.8, 0.7, 0.6, 0.4)
        output = self.directory / "evaluation" / "metrics.json"
        with patch("factoryshield.evaluation.configure_runtime"):
            with patch("factoryshield.evaluation.load_model") as loader:
                model = loader.return_value
                model.task = "detect"
                model.names = {0: "person", 1: "forklift"}
                model.val.return_value.box = box
                model.val.return_value.speed = {"inference": 8.0}
                with patch("factoryshield.evaluation.create_detector") as detector:
                    detector.return_value.detect.return_value = DetectionResult((), 10.0)
                    report = execute_evaluation(weights, self.config["output"] / "data.yaml",
                                                "val", "cpu", 640, output, 10)
                self.assertEqual(model.val.call_args.kwargs["conf"], 0.001)
                self.assertFalse(model.val.call_args.kwargs["rect"])
                model.val.assert_called_once()
        self.assertEqual(report["accuracy"]["per_class"]["forklift"]["recall"], 0.7)
        self.assertEqual(report["latency"]["mean_ms"], 10)
        self.assertTrue(output.is_file())


if __name__ == "__main__":
    unittest.main()
