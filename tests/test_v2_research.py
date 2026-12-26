"""V2 provenance gates, conversions, interpolation, quotas and registry regression tests without model downloads."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from factoryshield.artifacts import file_sha256
from factoryshield.cctv_store import CCTVStore
from factoryshield.model_registry import catalog, resolve
from factoryshield.research_annotations import export_cvat, import_verified
from factoryshield.research_dataset import canonical_box, components, convert_labels, partition, prepare, verify, write_json
from factoryshield.research_training import recipe


class ResearchTests(unittest.TestCase):
    """Reject silent data corruption and unsupported scientific claims at the research boundaries."""

    def setUp(self):
        """Create an independent, disposable raw-data directory for each test."""
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.raw = self.root / 'raw'
        self.raw.mkdir()

    def test_name_mapping_does_not_guess_vehicle_types(self):
        """Unknown trucks/telehandlers cannot silently become forklifts."""
        with self.assertRaises(ValueError):
            canonical_box('truck', [0, 0, 10, 10], 100, 100, {'forklift': 'forklift'})
        self.assertIsNone(canonical_box('truck', [0, 0, 10, 10], 100, 100, {'truck': None}))
        self.assertEqual(canonical_box('Person', [0, 0, 100, 100], 100, 100, {'Person': 'person'}), (0, .5, .5, 1, 1))

    def test_invalid_boxes_fail_without_silent_clipping(self):
        """Negative, zero-area and nonfinite annotations require correction."""
        for box in ([-1, 0, 10, 10], [0, 0, 0, 10], [0, 0, float('nan'), 10], [0, 0, 101, 10]):
            with self.assertRaises(ValueError):
                canonical_box('person', box, 100, 100, {'person': 'person'})

    def test_yolo_reversed_source_class_order(self):
        """Normalize numeric labels only through the reviewed source-name list."""
        (self.raw / 'labels.txt').write_text('0 .5 .5 .2 .4\n1 .5 .5 .2 .4\n')
        rows = convert_labels({'annotation': 'labels.txt', 'format': 'yolo', 'source_names': ['forklift', 'person'],
            'class_mapping': {'person': 'person', 'forklift': 'forklift'}}, self.raw, 100, 100)
        self.assertEqual([row[0] for row in rows], [1, 0])

    def test_coco_category_ids_and_dimensions(self):
        """Arbitrary COCO IDs map by name, and mismatched dimensions cannot corrupt training boxes."""
        write_json(self.raw / 'coco.json', {'images': [{'id': 5, 'width': 100, 'height': 100}],
            'categories': [{'id': 19, 'name': 'forklift'}],
            'annotations': [{'image_id': 5, 'category_id': 19, 'bbox': [10, 20, 30, 40]}]})
        record = {'annotation': 'coco.json', 'format': 'coco', 'image_id': 5, 'class_mapping': {'forklift': 'forklift'}}
        self.assertEqual(convert_labels(record, self.raw, 100, 100)[0], (1, .25, .4, .3, .4))
        with self.assertRaises(ValueError):
            convert_labels(record, self.raw, 200, 100)

    def test_voc_inclusive_coordinates(self):
        """VOC's one-based inclusive full-image box maps exactly to normalized full extent."""
        (self.raw / 'voc.xml').write_text('<annotation><size><width>100</width><height>100</height></size><object><name>person</name><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>100</xmax><ymax>100</ymax></bndbox></object></annotation>')
        rows = convert_labels({'annotation': 'voc.xml', 'format': 'voc', 'class_mapping': {'person': 'person'}}, self.raw, 100, 100)
        self.assertEqual(rows, [(0, .5, .5, 1, 1)])

    def test_source_and_near_duplicate_transitivity(self):
        """Cross-source perceptual neighbors join video groups transitively before splitting."""
        records = [{'id': str(index), 'group_keys': keys, 'phash': f'{value:016x}'} for index, keys, value in
                   [(0, ['video:A'], 0), (1, ['video:A'], 255), (2, ['video:B'], 254)]]
        grouped, near = components(records, 1)
        self.assertEqual(len(grouped), 1)
        self.assertEqual(near, [['1', '2']])

    def test_locked_related_splits_rejected(self):
        """0_te10/0_te11 or related variants cannot be forced across splits."""
        with self.assertRaises(ValueError):
            partition([{'split': 'train'}, {'split': 'test', 'unseen_source_verified': True}], [[0, 1]], 42)

    def test_test_requires_unseen_source_attestation(self):
        """Previously mined footage cannot receive a test label by renaming its split."""
        with self.assertRaises(ValueError):
            partition([{'split': 'test'}], [[0]], 42)

    def manifest(self, reviewed=True):
        """Create distinct fixture images with complete two-class labels and explicit locked source groups."""
        records = []
        for index, split in enumerate(('train', 'val', 'test')):
            image = np.random.default_rng(index).integers(0, 255, (100, 100, 3), dtype=np.uint8)
            cv2.imwrite(str(self.raw / f'{index}.png'), image)
            (self.raw / f'{index}.txt').write_text('0 .3 .3 .2 .2\n1 .7 .7 .2 .2\n')
            records.append({'id': str(index), 'image': f'{index}.png', 'annotation': f'{index}.txt',
                'format': 'yolo', 'source_names': ['person', 'forklift'], 'class_mapping': {'person': 'person', 'forklift': 'forklift'},
                'source_id': 'fixture', 'provenance': 'synthetic', 'reviewed': reviewed, 'reviewer': 'unit-test fixture',
                'exhaustive_classes': ['person', 'forklift'], 'group_keys': [f'scene:{index}'], 'split': split,
                'unseen_source_verified': True})
        path = self.root / 'manifest.json'
        write_json(path, {'source_root': 'raw', 'near_duplicate_distance': 0,
            'sources': [{'id': 'fixture', 'license': 'test fixture', 'url': 'local:test', 'use_approved': True}], 'images': records})
        return path

    def test_prepare_verify_immutability_and_all_artifacts(self):
        """Conversion leaves input bytes intact and catches later prepared-label tampering."""
        path = self.manifest()
        before = {item.name: file_sha256(item) for item in self.raw.iterdir()}
        result = prepare(path, self.root / 'prepared')
        self.assertTrue(result['training_ready'])
        self.assertTrue(verify(self.root / 'prepared')['independent_test_available'])
        self.assertEqual(before, {item.name: file_sha256(item) for item in self.raw.iterdir()})
        for name in ('dataset.yaml', 'dataset_manifest.json', 'class_distribution.csv', 'annotation_report.json',
                     'duplicate_report.json', 'source_license_manifest.json', 'dataset_preview.html', 'split_integrity_report.md'):
            self.assertTrue((self.root / 'prepared' / name).is_file())
        next((self.root / 'prepared/labels').rglob('*.txt')).write_text('')
        with self.assertRaises(ValueError):
            verify(self.root / 'prepared')

    def test_unverified_predictions_and_incomplete_people_are_quarantined(self):
        """A model proposal cannot certify exhaustive annotations or enter training as background."""
        result = prepare(self.manifest(False), self.root / 'prepared')
        self.assertFalse(result['training_ready'])
        self.assertEqual(result['records'], [])

    def test_expanded_class_manifest_requires_matching_exhaustive_review(self):
        path = self.manifest()
        spec = json.loads(path.read_text())
        spec['classes'] = ['person', 'forklift', 'pallet_truck']
        for record in spec['images']:
            record['source_names'].append('pallet_truck')
            record['class_mapping']['pallet_truck'] = 'pallet_truck'
            record['exhaustive_classes'] = spec['classes']
            with (self.raw / record['annotation']).open('a') as output:
                output.write('2 .5 .5 .1 .1\n')
        write_json(path, spec)
        result = prepare(path, self.root / 'expanded')
        self.assertTrue(result['training_ready'])
        self.assertEqual(verify(self.root / 'expanded')['classes'], spec['classes'])
        self.assertEqual(recipe(image_size=960)['imgsz'], 960)
        self.assertEqual(recipe(image_size=1280)['imgsz'], 1280)
        with self.assertRaises(ValueError):
            recipe(image_size=641)

    def test_registry_hash_and_untrained_candidate(self):
        """Changed or nonexistent weights cannot be selected even if their filename looks valid."""
        (self.root / 'models').mkdir()
        (self.root / 'configs').mkdir()
        weights = self.root / 'models/test.pt'
        weights.write_bytes(b'not loaded by registry')
        entry = {'id': 'v1', 'path': 'models/test.pt', 'sha256': file_sha256(weights), 'classes': ['person', 'forklift'],
                 'backend': 'pytorch-cpu', 'status': 'frozen_baseline'}
        write_json(self.root / 'configs/model_registry.json', {'default': 'v1', 'models': [entry]})
        self.assertTrue(catalog(self.root)[0]['available'])
        self.assertEqual(resolve(self.root, 'v1')[0], weights)
        weights.write_bytes(b'changed')
        self.assertFalse(catalog(self.root)[0]['available'])
        with self.assertRaises(ValueError):
            resolve(self.root, 'v1')
        with self.assertRaises(ValueError):
            resolve(self.root, 'v2')

    def test_storage_reservations_bound_scans_and_enforce_limit(self):
        """Reservations reduce repeated scans without granting unbounded or negative write credit."""
        store = CCTVStore(self.root, max_storage_bytes=100, min_free_bytes=0)
        with patch.object(store, 'used_bytes', return_value=0) as scan:
            for _ in range(5):
                store.check_space(10)
            self.assertEqual(scan.call_count, 1)
            with self.assertRaises(ValueError):
                store.check_space(-1)
        with patch.object(store, 'used_bytes', return_value=99):
            with self.assertRaises(ValueError):
                store.check_space(101)
        with patch.object(store, 'used_bytes', return_value=101):
            with self.assertRaises(ValueError):
                store.check_space(0)

    def test_training_recipe_is_bounded_and_training_only(self):
        """Default experiment avoids vertical flips, blind AMP and unbounded training."""
        self.assertEqual(recipe()['epochs'], 100)
        self.assertEqual(recipe(True)['epochs'], 2)
        self.assertEqual(recipe()['flipud'], 0)
        self.assertFalse(recipe()['amp'])
        with self.assertRaises(ValueError):
            recipe(batch=0)

    def test_cvat_requires_exact_human_ledger_and_retains_roles(self):
        """Interpolation can produce labels only after every selected frame is explicitly reviewed."""
        sequence = {'name': 'fixture', 'width': 100, 'height': 100, 'frames': [
            {'frame': 1, 'tracks': [{'track_id': 1, 'label': 'pedestrian', 'box': [10, 10, 20, 30]}]},
            {'frame': 2, 'tracks': []},
            {'frame': 3, 'tracks': [{'track_id': 1, 'label': 'pedestrian', 'box': [20, 10, 30, 30]}]}]}
        xml = self.root / 'annotations.xml'
        export_cvat(sequence, xml)
        task = self.root / 'task.json'
        write_json(task, {'width': 100, 'height': 100, 'frame_count': 3})
        review_path = self.root / 'review.json'
        review = {'task_sha256': file_sha256(task), 'annotation_sha256': file_sha256(xml), 'frames':
            {str(index): {'reviewer': 'fixture author', 'verified': False, 'exhaustive_classes': ['person', 'forklift']} for index in range(3)}}
        write_json(review_path, review)
        with self.assertRaises(ValueError):
            import_verified(task, xml, review_path, self.root / 'rejected')
        for item in review['frames'].values():
            item['verified'] = True
        write_json(review_path, review)
        result = import_verified(task, xml, review_path, self.root / 'accepted')
        self.assertTrue(result['complete_continuous_tracking_gt'])
        self.assertEqual(result['frames'][1][0]['box'], [15, 10, 25, 30])
        self.assertTrue(result['frames'][1][0]['interpolated'])
        self.assertEqual(result['frames'][1][0]['role'], 'unknown')


if __name__ == '__main__':
    unittest.main()
