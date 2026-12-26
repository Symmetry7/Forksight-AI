"""Industrial taxonomy, lifecycle counts and exact generalized-risk regression cases."""

from dataclasses import asdict, replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from factoryshield.calibration import FloorCalibration
from factoryshield.cctv_api import AnalysisOptions
from factoryshield.cctv_analysis import FrameAnalyzer
from factoryshield.collision_experiment import exact_motion
from factoryshield.collision_risk import CollisionRiskEngine, RiskObject
from factoryshield.detection import Detection, YOLODetector
from factoryshield.industrial import CameraCutDetector, SessionCounts, canonical_class
from factoryshield.industrial_risk import IndustrialRiskEngine, validate_zone, zone_entry_time
from factoryshield.motion import calibration_key
from factoryshield.research_dataset import canonical_box
from factoryshield.tracking import create_tracker
from factoryshield.virtual_camera import CONTROL_POINTS_M, VirtualCamera


class IndustrialTests(unittest.TestCase):
    def setUp(self):
        camera = VirtualCamera(40)
        self.calibration = FloorCalibration.fit(camera.project_floor(CONTROL_POINTS_M), CONTROL_POINTS_M,
                                               image_size=camera.image_size, camera_id=camera.camera_id)
        self.key = calibration_key(self.calibration)

    def obj(self, label, position, velocity=(0, 0)):
        return RiskObject(label + '_1', label, exact_motion(position, velocity, 0, self.key), .1, .1)

    def test_taxonomy_never_maps_generic_vehicle_to_forklift(self):
        self.assertIsNone(canonical_class('truck'))
        self.assertIsNone(canonical_class('car'))
        self.assertEqual(canonical_class('pallet truck'), 'pallet_truck')
        self.assertNotEqual(canonical_class('pallet'), canonical_class('loaded pallet'))

    def test_demonstration_rejects_modified_source_before_encoding(self):
        from factoryshield.video_production import produce

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'source.mp4'
            source.write_bytes(b'modified source fixture')
            record = {'source': str(source), 'source_sha256': '0' * 64,
                      'video': {'metadata': {'resolution': [1920, 1080], 'fps': 30}},
                      'session': {'status': 'completed', 'processed_frames': 1800, 'total_frames': 1800}}
            manifest = root / 'manifest.json'
            manifest.write_text(json.dumps({'records': [record, record]}))
            with self.assertRaisesRegex(ValueError, 'Source bytes changed'):
                produce(manifest, root / 'output', root / 'dashboard.webm')
            self.assertFalse((root / 'output').exists())

    def test_camera_change_invalidates_metric_reference_and_identity_history(self):
        options = AnalysisOptions(video_id='controlled-fixture').model_dump(exclude={'video_id'})
        analyzer = FrameAnalyzer({'options': options, 'metadata': {'fps': 30}})
        analyzer.calibration = self.calibration
        analyzer.estimators['P-1'] = object()
        analyzer.retained[1] = {'id': 'P-1'}
        analyzer.camera_cut(101)
        self.assertIsNone(analyzer.calibration)
        self.assertEqual((analyzer.scene_index, analyzer.frame_offset), (1, 100))
        self.assertEqual(analyzer.estimators, {})
        self.assertEqual(analyzer.retained, {})

    def test_visible_lost_and_cumulative_counts_are_distinct(self):
        counts = SessionCounts()
        worker = {'id': 'P-1', 'label': 'pedestrian', 'observed': True, 'reliable': False}
        asset = {'id': 'PT-2', 'label': 'pallet_truck', 'observed': True, 'reliable': True, 'speed_m_s': .3}
        first = counts.update([worker, asset])
        self.assertEqual((first['visible_workers'], first['visible_assets'], first['moving_assets']), (1, 1, 1))
        second = counts.update([{**worker, 'observed': False}])
        self.assertEqual(second['visible_workers'], 0)
        self.assertEqual(second['confirmed_tracks_by_class']['pedestrian'], 1)
        self.assertEqual(second['confirmed_tracks_by_class']['pallet_truck'], 1)

    def test_unknown_velocity_is_not_stationary_equipment(self):
        result = SessionCounts().update([{'id': 'F-1', 'label': 'forklift', 'observed': True, 'reliable': False, 'speed_m_s': None}])
        self.assertEqual(result['moving_assets'], 0)
        self.assertEqual(result['assets_with_unknown_motion'], 1)

    def test_active_worker_counts_deduplicate_multiple_hazards(self):
        pairs = [{'level': 'HIGH', 'pedestrian_id': 'P-1'}, {'level': 'CAUTION', 'pedestrian_id': 'P-1'},
                 {'level': 'UNKNOWN', 'pedestrian_id': 'P-2'}]
        result = SessionCounts().update([], pairs)
        self.assertEqual(result['workers_at_risk'], 1)
        self.assertEqual(result['active_risk_events'], 2)

    def test_camera_cut_ignores_small_changes_and_flags_abrupt_replacement(self):
        cuts = CameraCutDetector()
        self.assertFalse(cuts.update(np.zeros((120, 160, 3), np.uint8)))
        self.assertFalse(cuts.update(np.full((120, 160, 3), 12, np.uint8)))
        self.assertTrue(cuts.update(np.full((120, 160, 3), 255, np.uint8)))
        self.assertFalse(cuts.update(np.full((120, 160, 3), 255, np.uint8)))

    def test_new_asset_class_has_independent_stable_tracker_ids(self):
        for name in ('bytetrack', 'botsort'):
            tracker = create_tracker(name)
            inputs = (Detection('person', .95, (10, 10, 30, 50)), Detection('pallet_truck', .95, (50, 20, 100, 80)))
            first = tracker.update(inputs, 1, 0)
            second = tracker.update(tuple(reversed(inputs)), 2, .1)
            self.assertEqual({obj.label: obj.track_id for obj in first.tracks}, {obj.label: obj.track_id for obj in second.tracks})
            self.assertEqual(len(first.tracks), 2)
            tracker.reset()

    def test_expanded_training_mapping_requires_explicit_declared_classes(self):
        row = canonical_box('stacker', [0, 0, 20, 20], 100, 100, {'stacker': 'pallet_truck'}, ('person', 'pallet_truck'))
        self.assertEqual(row[0], 1)
        with self.assertRaises(ValueError):
            canonical_box('stacker', [0, 0, 20, 20], 100, 100, {'stacker': 'pallet_truck'})

    def test_generalized_forklift_result_preserves_original_mathematics(self):
        worker = self.obj('pedestrian', [5, 8], [-.5, 0])
        forklift = self.obj('forklift', [3, 8], [.5, 0])
        original = asdict(CollisionRiskEngine(self.calibration).evaluate(forklift, worker, 0))
        actual = IndustrialRiskEngine(self.calibration).evaluate_scene([forklift, worker], 0)['pairs'][0]
        for key, value in original.items():
            self.assertEqual(actual[key], value)

    def test_other_equipment_requires_explicit_footprint_and_calibration(self):
        worker = self.obj('pedestrian', [5, 8], [-.5, 0])
        asset = self.obj('pallet_truck', [3, 8], [.5, 0])
        self.assertEqual(IndustrialRiskEngine(self.calibration).evaluate_scene([worker, asset], 0)['level'], 'UNKNOWN')
        self.assertEqual(IndustrialRiskEngine(None, asset_radii={'pallet_truck': .8}).evaluate_scene([worker, asset], 0)['level'], 'UNKNOWN')
        self.assertEqual(IndustrialRiskEngine(self.calibration, asset_radii={'pallet_truck': .8}).evaluate_scene([worker, asset], 0)['level'], 'HIGH')

    def test_overhead_load_cannot_be_treated_as_ground_vehicle(self):
        worker = self.obj('pedestrian', [5, 8])
        load = self.obj('suspended_load', [5, 8])
        result = IndustrialRiskEngine(self.calibration).evaluate_scene([worker, load], 0)
        self.assertEqual(result['level'], 'UNKNOWN')
        with self.assertRaises(ValueError):
            IndustrialRiskEngine(self.calibration, asset_radii={'suspended_load': 1})

    def test_exact_zone_entry_edge_and_vertex_and_miss(self):
        polygon = np.array([[4, 4], [6, 4], [6, 6], [4, 6]], np.float32)
        self.assertAlmostEqual(zone_entry_time([1, 5], [1, 0], polygon, .5, 0, 5), 2.5)
        self.assertAlmostEqual(zone_entry_time([1, 5], [1, 0], polygon, .5, .1, 5), 2.5 / 1.1)
        self.assertIsNone(zone_entry_time([1, 1], [1, 0], polygon, .5, 0, 5))
        self.assertEqual(zone_entry_time([5, 5], [0, 0], polygon, .5, 0, 5), 0)

    def test_zone_requires_acknowledged_plane_and_supported_geometry(self):
        zone = {'id': 'zone-1', 'kind': 'restricted_machinery', 'points_m': [[4, 7], [6, 7], [6, 9], [4, 9]], 'plane_confirmed': False}
        worker = self.obj('pedestrian', [5, 8])
        self.assertEqual(IndustrialRiskEngine(self.calibration, zones=[zone]).evaluate_scene([worker], 0)['level'], 'UNKNOWN')
        zone['plane_confirmed'] = True
        result = IndustrialRiskEngine(self.calibration, zones=[zone]).evaluate_scene([worker], 0)
        self.assertEqual(result['level'], 'HIGH')
        self.assertTrue(result['pairs'][0]['inside_zone'])
        self.assertEqual(result['pairs'][0]['zone_id'], 'zone-1')
        approaching = self.obj('pedestrian', [2, 8], [1, 0])
        pair = IndustrialRiskEngine(self.calibration, zones=[zone]).evaluate_scene([approaching], 0)['pairs'][0]
        self.assertLess(pair['uncertainty_ttc_s'], pair['ttc_s'])
        self.assertEqual(pair['ttc_status'], 'possible_contact_within_horizon')

    def test_zone_input_rejects_nonconvex_duplicate_and_nonfinite_data(self):
        with self.assertRaises(ValueError):
            validate_zone({'points_m': [[0, 0], [2, 0], [1, .5], [2, 2], [0, 2]]})
        with self.assertRaises(ValueError):
            AnalysisOptions(video_id='test', asset_radii_m={'forklift': float('nan')})
        with self.assertRaises(ValueError):
            IndustrialRiskEngine(None).evaluate_scene([], float('nan'))

    def test_empty_scene_and_duplicate_ids_stay_unknown(self):
        engine = IndustrialRiskEngine(self.calibration)
        self.assertEqual(engine.evaluate_scene([], 0)['level'], 'UNKNOWN')
        worker = self.obj('pedestrian', [5, 8])
        self.assertEqual(engine.evaluate_scene([worker, worker], 0)['level'], 'UNKNOWN')

    def test_video_annotation_uses_unknown_and_preserves_source_pixels(self):
        from factoryshield.video_production import annotate

        source = np.full((1080, 1920, 3), 90, np.uint8)
        before = source.copy()
        payload = {'objects': [], 'risk': {'level': 'UNKNOWN', 'pairs': []}, 'timestamp_s': 0,
                   'frame_number': 1, 'counts': {'visible_workers': 0, 'visible_assets': 0}}
        rendered = annotate(source, payload, 'controlled unit fixture', 60, 10)
        self.assertEqual(rendered.shape, source.shape)
        np.testing.assert_array_equal(source, before)
        self.assertFalse(np.array_equal(rendered[:85], before[:85]))
