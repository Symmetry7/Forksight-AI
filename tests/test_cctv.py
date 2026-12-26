"""Actual upload/job/archive integration with explicitly injected detector outputs, not claimed YOLO accuracy."""

import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import cv2
from fastapi.testclient import TestClient
import numpy as np
from PIL import Image

from factoryshield.cctv_api import AnalysisOptions
from factoryshield.cctv_analysis import CCTVJobs
from factoryshield.cctv_store import CCTVStore, safe_filename
from factoryshield.dashboard_api import create_app
from factoryshield.detection import Detection, DetectionResult


class ControlledDetector:
    """Supply exact test boxes for lifecycle/scenario tests; this is not the production YOLO detector."""

    def __init__(self, scenario='crossing', delay=0):
        """Own a fresh frame counter for every analysis to test isolated identity histories."""
        self.number, self.scenario, self.delay = 0, scenario, delay

    def detect(self, frame):
        """Return controlled crossing, stationary, occluded, multiple or empty detections."""
        self.number += 1
        time.sleep(self.delay)
        if self.scenario == 'empty':
            return DetectionResult((), 1)
        offset = 0 if self.scenario == 'stationary' else self.number * 4
        boxes = [Detection('forklift', .94, (35 + offset, 105, 85 + offset, 155))]
        if self.scenario != 'occlusion' or self.number not in range(6, 11):
            boxes.append(Detection('pedestrian', .92, (255 - self.number * 4, 85, 275 - self.number * 4, 155)))
        if self.scenario == 'multiple':
            boxes.extend([Detection('forklift', .91, (25, 35, 75, 75)), Detection('pedestrian', .90, (260, 25, 280, 75))])
        return DetectionResult(tuple(boxes), 1)


class CCTVTests(unittest.TestCase):
    """Exercise the complete HTTP ingestion/processing/replay archive without downloading weights or opening cameras."""

    def setUp(self):
        """Create actual encoded test footage and a private archive with injectable inference."""
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        source = self.root / 'fixture.avi'
        writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*'MJPG'), 10, (320, 240))
        self.assertTrue(writer.isOpened())
        for number in range(20):
            frame = np.full((240, 320, 3), 40 + number * 3, np.uint8)
            cv2.putText(frame, str(number + 1), (5, 25), cv2.FONT_HERSHEY_SIMPLEX, .6, (230, 230, 230), 1)
            writer.write(frame)
        writer.release()
        self.video_bytes = source.read_bytes()
        self.scenario = 'crossing'
        self.delay = 0
        self.factories = 0
        self.image_open = Image.open
        self.store = CCTVStore(self.root, min_free_bytes=0)
        self.jobs = CCTVJobs(self.store, detector_factory=self.factory, prepare_runtime=False)
        self.client = TestClient(create_app(root=self.root, cctv=self.jobs))
        self.client.__enter__()

    def tearDown(self):
        """Stop every worker before removing its test archive and codec resources."""
        self.client.__exit__(None, None, None)
        Image.open = self.image_open
        self.temporary.cleanup()

    def factory(self, *arguments):
        """Count model creations so replay can be proven not to run inference again."""
        self.factories += 1
        return ControlledDetector(self.scenario, self.delay)

    def upload(self, name='warehouse.avi'):
        """Upload actual bytes through the browser-facing endpoint, not a local-path shortcut."""
        response = self.client.post('/api/cctv/videos', params={'filename': name}, content=self.video_bytes,
                                    headers={'content-type': 'application/octet-stream'})
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()

    def calibrate(self, video):
        """Supply an explicitly hypothetical measured test plane; no real camera calibration is claimed."""
        record = {'pixel_points': [[0, 0], [319, 0], [319, 239], [0, 239]],
                  'floor_points_m': [[0, 10], [10, 10], [10, 0], [0, 0]],
                  'plane_confirmed': True, 'contact_assumption_confirmed': True,
                  'measurement_note': 'Controlled test plane, not a real measured warehouse'}
        response = self.client.put(f"/api/cctv/videos/{video['id']}/calibration", json=record)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def start(self, video, **options):
        """Start a new background analysis with server-validated defaults."""
        response = self.client.post('/api/cctv/sessions', json={'video_id': video['id'], **options})
        self.assertEqual(response.status_code, 202, response.text)
        return response.json()

    def wait(self, session):
        """Poll until an actual lifecycle terminal state, bounded to avoid hanging tests."""
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            state = self.client.get(f"/api/cctv/sessions/{session['id']}").json()
            if state['status'] in ('completed', 'cancelled', 'error', 'interrupted'):
                return state
            time.sleep(.01)
        self.fail('Background job did not finish')

    def test_valid_upload_metadata_and_corrupt_file_cleanup(self):
        """Verify full decoding, native metadata and rejection/cleanup of corrupt or disallowed inputs."""
        video = self.upload('../../warehouse.avi')
        self.assertEqual(video['name'], 'warehouse.avi')
        self.assertEqual(video['metadata']['frame_count'], 20)
        self.assertEqual(video['metadata']['resolution'], [320, 240])
        self.assertEqual(video['metadata']['duration_s'], 2)
        self.assertEqual(self.client.get(video['poster_url']).status_code, 200)
        self.assertEqual(self.client.post('/api/cctv/videos?filename=broken.mp4', content=b'not video').status_code, 422)
        self.assertEqual(self.client.post('/api/cctv/videos?filename=payload.exe', content=b'x').status_code, 415)
        self.assertEqual(list((self.store.directory / 'staging').glob('*.part')), [])
        self.assertEqual(len(self.store.videos()), 1)

    def test_upload_reserves_each_streamed_chunk_once(self):
        """A declared upload size is checked without charging the same bytes twice."""
        with patch.object(self.store, 'check_space', wraps=self.store.check_space) as check:
            self.upload()
        self.assertEqual(check.call_args_list[0].args, ())
        self.assertEqual(check.call_args_list[1].args, (len(self.video_bytes),))

    def test_selected_model_does_not_require_v1_weights(self):
        """A verified candidate can run when the frozen V1 file is absent locally."""
        video = self.upload()
        weights = self.root / 'models/candidate.pt'
        weights.parent.mkdir()
        weights.write_bytes(b'candidate fixture')
        record = {'id': 'v2', 'name': 'V2 fixture', 'backend': 'pytorch-cpu', 'classes': ['person', 'forklift']}
        self.jobs.prepare_runtime = True
        with (patch('factoryshield.cctv_analysis.prepare_offline_runtime'),
              patch('factoryshield.cctv_analysis.resolve_registered_model', return_value=(weights, record)),
              patch.object(ControlledDetector, 'supported_classes', {'pedestrian', 'forklift'}, create=True)):
            session = self.wait(self.start(video, model_id='v2'))
        self.assertEqual(session['status'], 'completed', session['error'])
        self.assertEqual(session['model_version']['id'], 'v2')

    def test_progress_throttling_keeps_every_frame_and_final_counts(self):
        video = self.upload()
        with patch.object(self.store, 'save_session', wraps=self.store.save_session) as save:
            state = self.wait(self.start(video))
        self.assertEqual(state['status'], 'completed', state['error'])
        self.assertEqual(state['processed_frames'], 20)
        self.assertEqual(len(self.store.timeline(state['id'])), 20)
        self.assertLess(save.call_count, 20)
        self.assertIn('visible_workers', state['latest_counts'])

    def test_size_storage_origin_and_validation_bounds(self):
        """Reject excessive bytes, cross-origin mutation, invalid thresholds and missing source IDs."""
        self.store.max_upload_bytes = 5
        self.assertEqual(self.client.post('/api/cctv/videos?filename=large.avi', content=self.video_bytes).status_code, 413)
        self.assertEqual(self.client.post('/api/cctv/videos?filename=a.avi', content=b'xx', headers={'origin': 'https://untrusted.invalid'}).status_code, 403)
        self.assertEqual(self.client.post('/api/cctv/sessions', json={'video_id': 'missing'}).status_code, 404)
        self.assertEqual(self.client.post('/api/cctv/sessions', json={'video_id': 'missing', 'track_low_confidence': .9}).status_code, 422)
        with self.assertRaises(ValueError):
            self.store.managed('../../outside')
        with self.assertRaises(ValueError):
            safe_filename('bad\x00.avi')
        self.store.max_storage_bytes = 1
        with self.assertRaises(ValueError):
            self.store.check_space()

    def test_uncalibrated_stored_replay_and_exports(self):
        """Require UNKNOWN without calibration; read stable indexed IDs/images without model creation on replay."""
        video = self.upload('=formula.avi')
        session = self.wait(self.start(video))
        self.assertEqual(session['status'], 'completed', session['error'])
        self.assertEqual(session['processed_frames'], 20)
        self.assertEqual(session['risk_frames'], {'UNKNOWN': 20})
        endpoint = f"/api/cctv/sessions/{session['id']}/frames/12"
        before = self.factories
        payload = self.client.get(endpoint).json()
        self.assertEqual(payload, self.client.get(endpoint).json())
        self.assertEqual(self.factories, before)
        self.assertEqual(payload['timestamp_s'], 1.1)
        self.assertTrue(payload['objects'])
        self.assertTrue(all(obj['position_m'] is None and not obj['predictions'] for obj in payload['objects']))
        image = self.client.get(payload['image_url'])
        self.assertEqual(image.status_code, 200)
        decoded = cv2.imdecode(np.frombuffer(image.content, np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(decoded.shape[:2], (240, 320))
        incidents = self.client.get('/api/cctv/incidents', params={'session_id': session['id']}).json()
        self.assertLess(len(incidents), 5)
        self.assertEqual(self.client.get(incidents[0]['evidence_url']).status_code, 200)
        exported = self.client.get(f"/api/cctv/sessions/{session['id']}/export/json").json()
        self.assertEqual(exported['session']['id'], session['id'])
        csv_text = self.client.get(f"/api/cctv/sessions/{session['id']}/export/csv").text
        self.assertIn("'=formula.avi", csv_text)
        self.assertEqual(self.client.get(f"/api/cctv/sessions/{session['id']}/frames/21").status_code, 404)

    def test_user_calibration_causal_metrics_and_version_freeze(self):
        """Preserve real-reference provenance and prevent calibration edits from rewriting existing frame risk."""
        video = self.calibrate(self.upload())
        self.assertEqual(video['calibration']['description']['provenance'], 'user_measured_unverified')
        session = self.wait(self.start(video, workflow='progressive'))
        self.assertEqual(session['status'], 'completed', session['error'])
        self.assertGreater(session['reliable_motion_observations'], 0)
        payload = self.store.frame(session['id'], 15)
        self.assertTrue(any(pair['current_center_distance_m'] is not None for pair in payload['risk']['pairs']))
        self.assertTrue(any(obj['prediction_pixels'] for obj in payload['objects']))
        self.assertEqual(self.client.delete(f"/api/cctv/videos/{video['id']}/calibration").status_code, 200)
        self.assertEqual(self.store.frame(session['id'], 15), payload)
        next_run = self.wait(self.start(video))
        self.assertEqual(next_run['risk_frames'], {'UNKNOWN': 20})
        self.assertNotEqual(session['id'], next_run['id'])

    def test_calibration_rejects_unmeasured_or_degenerate_points(self):
        """Do not convert an acknowledgement-free or collinear floor sketch into metric evidence."""
        video = self.upload()
        base = {'pixel_points': [[0, 0], [1, 1], [2, 2], [3, 3]], 'floor_points_m': [[0, 0], [1, 0], [1, 1], [0, 1]],
                'plane_confirmed': True, 'contact_assumption_confirmed': True, 'measurement_note': 'Controlled test'}
        self.assertEqual(self.client.put(f"/api/cctv/videos/{video['id']}/calibration", json=base).status_code, 422)
        base['plane_confirmed'] = False
        self.assertEqual(self.client.put(f"/api/cctv/videos/{video['id']}/calibration", json=base).status_code, 422)

    def test_stationary_occluded_multiple_and_empty_scenarios(self):
        """Exercise exact controlled detector scenarios through actual decoding, association and risk modules."""
        video = self.calibrate(self.upload())
        for scenario in ('stationary', 'occlusion', 'multiple', 'empty'):
            with self.subTest(scenario=scenario):
                self.scenario = scenario
                state = self.wait(self.start(video))
                self.assertEqual(state['status'], 'completed', state['error'])
                frames = [self.store.frame(state['id'], number) for number in range(1, 21)]
                if scenario == 'stationary':
                    self.assertTrue(any(obj['label'] == 'forklift' and obj['speed_m_s'] == 0 for obj in frames[-1]['objects']))
                elif scenario == 'occlusion':
                    self.assertTrue(any(not obj['observed'] for frame in frames for obj in frame['objects']))
                    self.assertTrue(any(frame['risk']['level'] == 'UNKNOWN' for frame in frames[5:10]))
                elif scenario == 'multiple':
                    self.assertEqual(sum(obj['observed'] for obj in frames[-1]['objects']), 4)
                else:
                    self.assertTrue(all(not frame['objects'] and frame['risk']['level'] == 'UNKNOWN' for frame in frames))

    def test_cancellation_concurrency_persistence_and_deletion(self):
        """Stop a real background worker safely, preserve its partial archive, and explicitly delete managed data."""
        video = self.upload()
        self.delay = .08
        state = self.start(video)
        self.assertEqual(self.client.post('/api/cctv/sessions', json={'video_id': video['id']}).status_code, 409)
        self.assertEqual(self.client.delete(f"/api/cctv/videos/{video['id']}").status_code, 409)
        time.sleep(.15)
        self.client.post(f"/api/cctv/sessions/{state['id']}/cancel")
        terminal = self.wait(state)
        self.assertEqual(terminal['status'], 'cancelled')
        self.assertTrue(terminal['partial'])
        self.assertLess(terminal['processed_frames'], 20)
        restarted = CCTVStore(self.root, min_free_bytes=0)
        self.assertEqual(restarted.session(state['id'])['status'], 'cancelled')
        self.assertEqual(self.client.delete(f"/api/cctv/videos/{video['id']}").status_code, 200)
        self.assertEqual(self.store.videos(), [])
        self.assertEqual(self.store.incidents(), [])

    def test_interrupted_and_worker_error_are_explicit(self):
        """Recover queued jobs as interrupted and retain terminal errors without false completion."""
        video = self.upload()
        queued = self.store.create_session(video['id'], AnalysisOptions(video_id=video['id']).model_dump(exclude={'video_id'}))
        restarted = CCTVStore(self.root, min_free_bytes=0)
        self.assertEqual(restarted.session(queued['id'])['status'], 'interrupted')
        def fail(*arguments):
            """Inject a model initialization failure rather than downloading a replacement model."""
            raise RuntimeError('Injected model failure')
        self.jobs.detector_factory = fail
        state = self.wait(self.start(video))
        self.assertEqual(state['status'], 'error')
        self.assertEqual(state['processed_frames'], 0)
        self.assertNotIn('Injected model failure', state['error'])
        self.assertIn('server log', state['error'])

    def test_upload_errors_hide_private_paths_and_use_configured_byte_limit(self):
        self.store.max_upload_bytes = 123
        response = self.client.post('/api/cctv/videos?filename=fixture.avi', content=self.video_bytes)
        self.assertEqual(response.status_code, 413)
        self.assertIn('123 byte', response.json()['detail'])
        self.store.max_upload_bytes = len(self.video_bytes) + 1
        for error in [OSError('C:/private/source.mp4'), ValueError('C:/private/source.mp4')]:
            with patch.object(self.store, 'validate_upload', side_effect=error), self.assertLogs('factoryshield.cctv_api', level='ERROR'):
                response = self.client.post('/api/cctv/videos?filename=fixture.avi', content=self.video_bytes)
            self.assertEqual(response.status_code, 400)
            self.assertNotIn('private', response.text)
            self.assertNotIn(type(error).__name__, response.text)
            self.assertIn('server log', response.text)

    def test_calibration_exposes_unverified_provenance_and_fit_diagnostics(self):
        record = self.calibrate(self.upload())['calibration']
        self.assertIn('not independently verified', record['warning'])
        self.assertEqual(record['description']['provenance'], 'user_measured_unverified')
        self.assertEqual(record['description']['fit']['inliers'], 4)
        self.assertEqual(record['description']['fit']['control_points'], 4)
        self.assertGreaterEqual(record['description']['fit']['all_control_rms_px'], 0)

    def test_unverified_timing_withholds_motion_even_with_floor_references(self):
        """An unavailable capture timebase must not become reliable velocity merely because a homography exists."""
        video = self.calibrate(self.upload())
        self.assertTrue(video['metadata']['timing_reliable'])
        metadata = {**video['metadata'], 'timing_reliable': False, 'timestamp_basis': 'explicit unverified timing fixture'}
        with self.store.connect() as connection:
            connection.execute('UPDATE videos SET metadata=? WHERE id=?', (json.dumps(metadata), video['id']))
        state = self.wait(self.start(video))
        self.assertEqual(state['status'], 'completed', state['error'])
        self.assertEqual(state['reliable_motion_observations'], 0)
        self.assertEqual(state['risk_frames'], {'UNKNOWN': 20})
        self.assertEqual(self.store.timeline(state['id']), self.store.timestamps(video['id']))

    def test_disappearing_wal_sidecar_and_missing_frame_are_controlled(self):
        """Plant a storage-scan race and a missing archived image, proving neither becomes silent valid evidence."""
        video = self.upload()
        state = self.wait(self.start(video))
        path = self.store.managed(f"sessions/{state['id']}/frames/000003.jpg")
        path.unlink()
        self.assertEqual(self.client.get(f"/api/cctv/sessions/{state['id']}/frames/3.jpg").status_code, 404)
        event = self.store.incidents(state['id'])[0]
        self.store.managed(f"sessions/{state['id']}/evidence/{event['id']}.jpg").unlink()
        self.assertEqual(self.client.get(f"/api/cctv/incidents/{event['id']}/evidence.jpg").status_code, 404)
        directory = self.store.directory
        disappearing = Mock()
        disappearing.is_file.return_value = True
        disappearing.stat.side_effect = FileNotFoundError('WAL sidecar removed between enumeration and stat')
        self.store.directory = Mock()
        self.store.directory.rglob.return_value = [disappearing]
        self.assertEqual(self.store.used_bytes(), 0)
        self.store.directory = directory

    def test_decoder_timestamps_cannot_bypass_duration_limit(self):
        """Reject a short frame-count container whose decoder-reported time span exceeds the upload budget."""
        capture = cv2.VideoCapture(str(self.root / 'fixture.avi'))
        proxy = Mock(wraps=capture)
        proxy.get.side_effect = lambda property_id: capture.get(property_id) * (1000 if property_id == cv2.CAP_PROP_POS_MSEC else 1)
        with patch('factoryshield.cctv_store.cv2.VideoCapture', return_value=proxy):
            response = self.client.post('/api/cctv/videos?filename=long-gap.avi', content=self.video_bytes)
        self.assertEqual(response.status_code, 422)
        self.assertIn('presentation timestamps', response.json()['detail'])
        self.assertEqual(self.store.videos(), [])

    def test_camera_lab_and_uploaded_jobs_cannot_reset_each_others_trackers(self):
        """Share an API start gate so legacy camera trackers and uploaded-video trackers never run concurrently."""
        video = self.upload()
        lab = self.client.post('/api/session', json={'mode': 'simulation'})
        self.assertEqual(lab.status_code, 200)
        self.assertEqual(self.client.post('/api/cctv/sessions', json={'video_id': video['id']}).status_code, 409)
        self.client.post('/api/control', json={'action': 'stop'})
        self.delay = .05
        state = self.start(video)
        self.assertEqual(self.client.post('/api/session', json={'mode': 'simulation'}).status_code, 409)
        self.client.post(f"/api/cctv/sessions/{state['id']}/cancel")
        self.assertEqual(self.wait(state)['status'], 'cancelled')


if __name__ == '__main__':
    unittest.main()
