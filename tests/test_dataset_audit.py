"""Verify local dataset auditing with tiny generated fixtures and no model downloads."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import cv2
import numpy as np

from factoryshield.artifacts import file_sha256
from factoryshield.dataset_audit import (
    audit_dataset, create_previews, duplicate_groups, extract_verified,
    inspect_image_metadata, parse_annotations, verify_extracted_archive,
)


class DatasetAuditTests(unittest.TestCase):
    """Check counting, geometry, corruption, provenance caution and safe source handling."""

    def setUp(self) -> None:
        """Create one valid generated image, one corrupt fixture and a matching local ZIP."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.root = self.directory / "source"
        (self.root / "images/train").mkdir(parents=True)
        (self.root / "labels/train").mkdir(parents=True)
        self.image = self.root / "images/train/image.png"
        self.assertTrue(cv2.imwrite(str(self.image), np.full((64, 80, 3), 100, np.uint8)))
        self.label = self.root / "labels/train/image.txt"
        self.label.write_text("0 0.25 0.5 0.25 0.5\n1 0.75 0.5 0.25 0.5\n", encoding="utf-8")
        corrupt = self.root / "images/train/corrupt.jpg"
        corrupt.write_bytes(b"not an image")
        manifest = [{"file": path.name, "split": "train", "sha256": file_sha256(path),
                     "annotations": 2 if path == self.image else 0} for path in (self.image, corrupt)]
        (self.root / "manifest.jsonl").write_text("\n".join(map(json.dumps, manifest)), encoding="utf-8")
        self.archive = self.directory / "source.zip"
        with zipfile.ZipFile(self.archive, "w") as archive:
            for path in self.root.rglob("*"):
                if path.is_file():
                    archive.write(path, "source/" + path.relative_to(self.root).as_posix())
        self.config = {"root": self.root, "archive": self.archive,
                       "archive_sha256": file_sha256(self.archive), "expected_images": 2,
                       "source_names": ["Person", "forklift"], "perceptual_distance": 6}

    def test_annotation_counts_and_geometry_flags(self) -> None:
        """Keep raw class counts but distinguish strict rounding flags from valid boxes."""
        self.label.write_text("0 0.5 0.5 1.00000 1\n1 0.09124 0.5 0.18249 0.3\n"
                              "2 0.5 0.5 0.2 0.2\n0 nan 0.5 0.2 0.2\n", encoding="utf-8")
        report = parse_annotations(self.label, self.config["source_names"], 80, 64)
        self.assertEqual(report["class_counts"], {"person": 1, "forklift": 1})
        self.assertEqual(report["valid_class_counts"], {"person": 1})
        self.assertEqual(len(report["errors"]), 3)
        self.assertAlmostEqual(report["errors"][0]["edge_excursion_normalized"], 0.000005)
        self.assertEqual(len(report["preview_boxes"]), 2)
        self.assertTrue(report["preview_boxes"][1]["bounds_flag"])

    def test_duplicate_rows_overlap_and_small_boxes(self) -> None:
        """Flag duplicate annotations, overlapping targets and sub-four-pixel boxes."""
        self.label.write_text("0 0.5 0.5 0.01 0.01\n" * 2, encoding="utf-8")
        report = parse_annotations(self.label, self.config["source_names"], 80, 64)
        self.assertEqual(report["duplicate_rows"], 1)
        self.assertEqual(report["overlap_candidates"], [[1, 2]])
        self.assertEqual(report["tiny_target_boxes"], 2)

    def test_missing_empty_and_unreadable_labels(self) -> None:
        """Report label failures instead of silently treating unreadable content as negatives."""
        self.assertTrue(parse_annotations(self.directory / "absent", ["person"], 64, 64)["missing"])
        self.label.write_text("", encoding="utf-8")
        self.assertTrue(parse_annotations(self.label, ["person"], 64, 64)["empty"])
        self.label.write_bytes(b"\xff\xfe")
        self.assertEqual(len(parse_annotations(self.label, ["person"], 64, 64)["errors"]), 1)

    def test_exact_groups_exclude_unknown_hashes(self) -> None:
        """Only equal known fingerprints form duplicate groups."""
        records = [{"image": "a", "hash": "same"}, {"image": "b", "hash": "same"},
                   {"image": "c", "hash": None}, {"image": "d", "hash": None}]
        self.assertEqual(duplicate_groups(records, "hash"), [["a", "b"]])

    def test_archive_integrity_detects_changed_labels(self) -> None:
        """Check every extracted source file, not only publisher image hashes."""
        self.assertEqual(verify_extracted_archive(self.config)["mismatches"], [])
        self.label.write_text("changed", encoding="utf-8")
        self.assertEqual(len(verify_extracted_archive(self.config)["mismatches"]), 1)

    def test_extract_rejects_checksum_overwrite_and_traversal(self) -> None:
        """Refuse mismatched archives, existing source files and escaping ZIP paths."""
        with self.assertRaises(ValueError):
            extract_verified({**self.config, "archive_sha256": "wrong"})
        with self.assertRaises(FileExistsError):
            extract_verified(self.config)
        with zipfile.ZipFile(self.archive, "w") as archive:
            archive.writestr("../escaped.txt", "unsafe")
        self.config["archive_sha256"] = file_sha256(self.archive)
        with self.assertRaises(ValueError):
            extract_verified(self.config)
        self.assertFalse((self.directory.parent / "escaped.txt").exists())

    def test_complete_audit_keeps_unknown_origin_and_human_review(self) -> None:
        """Count local files, report corruption and preserve an existing human review CSV."""
        output = self.directory / "audit"
        output.mkdir()
        review = output / "provenance_review.csv"
        review.write_text("human work", encoding="utf-8")
        with patch("factoryshield.dataset_audit.hardware_snapshot", return_value={}), \
                patch("factoryshield.dataset_audit.create_previews", return_value={}):
            report = audit_dataset(self.config, output)
        self.assertEqual(report["images"], 2)
        self.assertEqual(report["images_with_both"], 1)
        self.assertEqual(len(report["corrupted_images"]), 1)
        self.assertEqual(len(report["missing_labels"]), 1)
        self.assertEqual(report["provenance"]["unknown"], 2)
        self.assertFalse(report["training_started"])
        self.assertFalse(report["prepared_dataset_created"])
        self.assertEqual(review.read_text(encoding="utf-8"), "human work")

    def test_previews_use_annotations_not_model_predictions(self) -> None:
        """Render seeded target boxes with explicit unknown origin using only local fixtures."""
        annotation = parse_annotations(self.label, self.config["source_names"], 80, 64)
        record = {"index": 1, "image": self.image.relative_to(self.root).as_posix(),
                  "split": "train", "decode_ok": True, "annotation": annotation}
        output = self.directory / "previews"
        result = create_previews(self.root, [record], output, 42)
        self.assertEqual(result["random_indices"], [1])
        self.assertIsNotNone(cv2.imread(str(output / "random_preview.jpg")))
        self.assertIn("origin is unverified", (output / "index.html").read_text(encoding="utf-8"))
        self.assertEqual(inspect_image_metadata(self.image)["exif_tags"], {})


if __name__ == "__main__":
    unittest.main()
