"""Test safe archive ingestion and explicit annotation mapping without loading a model."""

import csv
import importlib.util
from pathlib import Path
import tempfile
import unittest
import zipfile


SPEC = importlib.util.spec_from_file_location('supplied_cctv', Path(__file__).resolve().parents[1] / 'scripts/test_supplied_cctv.py')
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class SuppliedCCTVTests(unittest.TestCase):
    """Keep source archives unchanged and distinguish operator, payload and forklift annotation conventions."""

    def test_unsafe_archive_is_rejected(self):
        """Reject traversal before it can write outside the private extraction directory."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / 'unsafe.zip'
            with zipfile.ZipFile(archive, 'w') as target:
                target.writestr('../escaped.txt', 'not allowed')
            with self.assertRaises(ValueError):
                MODULE.extract_checked(archive, root / 'extracted')
            self.assertFalse((root / 'escaped.txt').exists())

    def test_safe_archive_has_integrity_manifest(self):
        """Read every entry fully, preserve original bytes and record content hashes."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / 'safe.zip'
            with zipfile.ZipFile(archive, 'w') as target:
                target.writestr('reference/readme.txt', 'local evaluation only')
            original = archive.read_bytes()
            result = MODULE.extract_checked(archive, root / 'extracted')
            self.assertEqual(archive.read_bytes(), original)
            self.assertEqual(result['files'][0]['sha256'], MODULE.digest(root / 'extracted/reference/readme.txt'))

    def test_synthetic_box_conventions_are_explicit(self):
        """Include the seated operator as a person and union cargo only in the named sensitivity analysis."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'reference').mkdir()
            with (root / 'reference/boxes_720p.csv').open('w', newline='') as target:
                writer = csv.writer(target)
                writer.writerow(['clip_id', 'frame', 'track_id', 'class', 'x1', 'y1', 'x2', 'y2'])
                writer.writerows([['clip_01', 0, 1, 'forklift', 10, 10, 50, 60],
                    ['clip_01', 0, 2, 'operator', 20, 15, 30, 30], ['clip_01', 0, 3, 'payload', 40, 5, 70, 50]])
            primary = MODULE.reference_boxes(root, 'CCTV_720p_no_text', 'clip_01')[0]
            alternate = MODULE.reference_boxes(root, 'CCTV_720p_no_text', 'clip_01', 'body_and_payload')[0]
            self.assertEqual([item['label'] for item in primary], ['forklift', 'pedestrian'])
            self.assertEqual(primary[0]['box'], [10, 10, 50, 60])
            self.assertEqual(alternate[0]['box'], [10, 5, 70, 60])
