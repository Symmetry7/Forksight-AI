"""Check read-only quality proposals, measurement semantics and explicit review evidence."""

from decimal import Decimal
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from factoryshield.quality_review import (
    clipping_proposal, forklift_features, prepare_review, record_review_status, select_strata,
)


class QualityReviewTests(unittest.TestCase):
    """Use generated coordinates and tiny metadata fixtures, never downloaded data."""

    def test_decimal_rounding_proposals_stay_inside_image(self) -> None:
        """Clip either border exactly without changing class or applying the proposed edit."""
        for line in ("5 0.5 0.574780 0.2 0.850450", "10 0.091240 0.5 0.182490 0.3"):
            result = clipping_proposal(line)
            self.assertEqual(result["maximum_edge_change"], 0.000005)
            self.assertEqual(result["numerical_classification"], "rounding_scale")
            self.assertEqual(result["original"], line)
            self.assertFalse(result["applied"])
            _, center_x, center_y, width, height = map(Decimal, result["proposed"].split())
            self.assertGreaterEqual(center_x - width / 2, 0)
            self.assertGreaterEqual(center_y - height / 2, 0)
            self.assertLessEqual(center_x + width / 2, 1)
            self.assertLessEqual(center_y + height / 2, 1)

    def test_large_defects_and_invalid_boxes_are_not_silently_accepted(self) -> None:
        """Separate larger geometry defects and refuse nonfinite, erased or malformed boxes."""
        self.assertEqual(clipping_proposal("1 0.1 0.5 0.5 0.2")["numerical_classification"], "needs_investigation")
        for line in ("5 nan 0.5 0.2 0.3", "0 0.5 0.5 -1 1", "-1 0.5 0.5 1 1", "0 2 2 0.1 0.1", "bad"):
            with self.subTest(line=line), self.assertRaises(ValueError):
                clipping_proposal(line)

    def test_size_and_luma_proxies_do_not_infer_occlusion_or_origin(self) -> None:
        """Measure square-letterboxed size bins while keeping semantic tags unreviewed."""
        boxes = [{"class": "forklift", "line": index + 1, "xyxy": [100, 100, 100 + width, 100 + width]}
                 for index, width in enumerate((10, 100, 300))]
        record = {"index": 1, "image": "fixture.png", "split": "train", "annotation": {"preview_boxes": boxes}}
        features = forklift_features(record, np.full((1000, 1000, 3), 30, np.uint8))
        self.assertEqual([feature["size_bin_640"] for feature in features], ["small", "medium", "large"])
        self.assertTrue(all(feature["mean_box_luma"] == 30 for feature in features))
        self.assertTrue(all(feature["origin"] == "unknown" and feature["occlusion"] == "unreviewed"
                            for feature in features))

    def test_overlap_is_only_bounding_box_intersection(self) -> None:
        """Compute a 25% person-overlap proxy without asserting that 25% of the forklift is occluded."""
        record = {"index": 1, "image": "fixture.png", "split": "val", "annotation": {"preview_boxes": [
            {"class": "forklift", "line": 1, "xyxy": [0, 0, 100, 100]},
            {"class": "person", "line": 2, "xyxy": [0, 0, 50, 50]}]}}
        result = forklift_features(record, np.zeros((100, 100, 3), np.uint8))[0]
        self.assertEqual(result["person_overlap_fraction_max"], 0.25)
        self.assertTrue(result["touches_image_border"])
        self.assertEqual(result["occlusion"], "unreviewed")

    def test_strata_are_repeatable_and_retain_negative_cohorts(self) -> None:
        """Include every forklift-only and neither-target image without assigning test splits."""
        counts = [{"person": 1}, {"forklift": 1}, {}, {"person": 1, "forklift": 1}]
        records = [{"index": index + 1, "annotation": {"class_counts": count}}
                   for index, count in enumerate(counts)]
        features = [{"index": index, "split": "train", "size_bin_640": "small",
                     "mean_box_luma": 100, "person_overlap_fraction_max": 0} for index in (2, 4)]
        first = select_strata(records, features, 42)
        self.assertEqual(first, select_strata(records, features, 42))
        self.assertIn("forklift_only", first["reasons"]["2"])
        self.assertIn("neither_target", first["reasons"]["3"])

    def test_existing_review_outputs_are_protected(self) -> None:
        """Refuse an existing evidence directory before inspecting or changing any source."""
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileExistsError):
                prepare_review({}, Path("unused"), Path(directory))

    def test_review_log_requires_exact_evidence_and_coverage(self) -> None:
        """Bind explicit visual review to all selected evidence without granting expert signoff."""
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            hashes = {"source_archive_sha256": "source", "audit_sha256": "audit", "records_sha256": "records"}
            (output / "summary.json").write_text(json.dumps(hashes), encoding="utf-8")
            flags = [{"flag_id": 1, "visual_status": "pending"}, {"flag_id": 2, "visual_status": "pending"}]
            (output / "flags.json").write_text(json.dumps(flags), encoding="utf-8")
            (output / "strata.json").write_text(json.dumps({"indices": [10, 20]}), encoding="utf-8")
            review = {**hashes, "flag_review": {"reviewed_flag_id_ranges_inclusive": [[1, 1]]},
                      "stratified_review": {"reviewed_indices": [10, 20]},
                      "reviewer": "fixture reviewer", "expert_signoff": False}
            review_path = output / "review.json"
            review_path.write_text(json.dumps(review), encoding="utf-8")
            with self.assertRaises(ValueError):
                record_review_status(output, review_path)
            review["flag_review"]["reviewed_flag_id_ranges_inclusive"] = [[1, 2]]
            review_path.write_text(json.dumps(review), encoding="utf-8")
            status = record_review_status(output, review_path)
            self.assertEqual(status["flags_visually_screened"], 2)
            self.assertFalse(status["semantic_quality_approved"])
            self.assertFalse(status["source_modified"])
            with self.assertRaises(FileExistsError):
                record_review_status(output, review_path)


if __name__ == "__main__":
    unittest.main()
