"""Cancellable CPU video jobs reusing FactoryShield's detector, tracker, calibration, motion and risk engine."""

from dataclasses import asdict
import hashlib
import math
import logging
import threading
from time import perf_counter
import uuid

import cv2

from factoryshield.calibration import CalibrationError, FloorCalibration, box_bottom_center
from factoryshield.collision_risk import RiskConfig, RiskObject
from factoryshield.cctv_store import utc_now
from factoryshield.dashboard_pipeline import prepare_offline_runtime
from factoryshield.detection import create_detector
from factoryshield.motion import MotionEstimator, project_observation
from factoryshield.model_registry import resolve as resolve_registered_model
from factoryshield.tracking import TrackerConfig, create_tracker
from factoryshield.industrial import CameraCutDetector, PREFIXES, SessionCounts, motion_state
from factoryshield.industrial_risk import IndustrialRiskEngine
from factoryshield.video_stream import VideoStream


def restored_calibration(state):
    """Rebuild only this session's frozen, explicitly user-confirmed planar reference mapping."""
    record = state.get('calibration')
    if not record or not record.get('plane_confirmed') or not record.get('contact_assumption_confirmed'):
        return None
    return FloorCalibration.fit(record['pixel_points'], record['floor_points_m'],
        image_size=tuple(state['metadata']['resolution']), camera_id=state['video_id'], provenance='user_measured_unverified')


def evidence_image(frame, payload):
    """Capture actual tracked boxes and the frame's assessment, visibly scoped to recorded experimental evidence."""
    image = frame.copy()
    scale = max(1, image.shape[1] / 1280)
    for obj in payload['objects']:
        if not obj.get('observed') or not obj.get('box'):
            continue
        left, top, right, bottom = map(round, obj['box'])
        color = (60, 185, 245) if obj['label'] == 'forklift' else (240, 175, 85)
        cv2.rectangle(image, (left, top), (right, bottom), color, max(1, round(scale)))
        cv2.putText(image, f"{obj['id']} {obj['confidence']:.2f}", (left, max(22, top - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, .55 * scale, color, max(1, round(scale)), cv2.LINE_AA)
    text = f"ForkSight AI | RECORDED {payload['timestamp_s']:.3f}s | Frame {payload['frame_number']} | {payload['risk']['level']} | Experimental, not safety validated"
    cv2.rectangle(image, (0, image.shape[0] - round(34 * scale)), (image.shape[1], image.shape[0]), (24, 24, 24), -1)
    cv2.putText(image, text, (round(10 * scale), image.shape[0] - round(12 * scale)),
                cv2.FONT_HERSHEY_SIMPLEX, .45 * scale, (235, 235, 235), 1, cv2.LINE_AA)
    return image


class FrameAnalyzer:
    """Translate actual current/lost tracks into causal calibrated observations without fabricating class coverage."""

    def __init__(self, state, timestamps=None):
        """Bind one immutable session calibration and one independent motion history per track identity."""
        self.state = state
        self.timestamps = timestamps
        self.calibration = restored_calibration(state)
        self.estimators = {}
        self.retained = {}
        self.scene_index = 0
        self.frame_offset = 0
        self.counts = SessionCounts()
        self.risk_config = RiskConfig(horizon_s=state['options'].get('horizon_s', 3),
            forklift_radius_m=state['options']['forklift_radius_m'],
            pedestrian_radius_m=state['options']['pedestrian_radius_m'])
        self.engine = IndustrialRiskEngine(self.calibration, self.risk_config,
            asset_radii=state['options'].get('asset_radii_m'), zones=state['options'].get('zones', []))

    def camera_cut(self, frame_number=1):
        """Invalidate calibration and trajectories after a suspected camera change; never reuse identities across it."""
        self.scene_index += 1
        self.frame_offset = frame_number - 1
        self.calibration = None
        self.estimators.clear()
        self.retained.clear()
        self.engine = IndustrialRiskEngine(None, self.risk_config,
            asset_radii=self.state['options'].get('asset_radii_m'), zones=self.state['options'].get('zones', []))

    def analyze(self, detection, tracking, number):
        """Build one timestamped evidence frame; missing contacts, lost IDs and uncalibrated pairs remain UNKNOWN."""
        timestamp = self.timestamps[number - 1] if self.timestamps else (number - 1) / self.state['metadata']['fps']
        objects, risk_objects = [], []
        for track in tracking.tracks:
            identifier = f"{PREFIXES[track.label]}-{track.track_id:03d}"
            if self.scene_index:
                identifier = f'S{self.scene_index}-{identifier}'
            self.retained[track.track_id] = {'id': identifier, 'label': track.label, 'confidence': track.confidence}
            estimator = self.estimators.get(identifier)
            projection_error = None
            if self.calibration and self.state['metadata'].get('timing_reliable', False):
                if estimator is None:
                    estimator = self.estimators[identifier] = MotionEstimator(self.calibration)
                try:
                    estimator.add(project_observation(self.calibration, timestamp, box_bottom_center(track.box),
                        camera_id=self.state['video_id'], image_size=tuple(self.state['metadata']['resolution']), plane_confirmed=True))
                except CalibrationError as error:
                    projection_error = str(error)
            estimate = estimator.estimate(timestamp) if estimator else None
            reliable = bool(estimate and estimate.reliable and not projection_error)
            risk_objects.append(RiskObject(identifier, track.label, estimate if not projection_error else None,
                self.state['options']['position_uncertainty_m'], self.state['options']['velocity_uncertainty_m_s']))
            horizons = sorted({horizon for horizon in (.5, 1, 2, 3, self.risk_config.horizon_s) if horizon <= self.risk_config.horizon_s})
            predictions = [asdict(item) for item in estimator.predict(estimate, horizons)] if reliable else []
            prediction_pixels = []
            for prediction in predictions:
                if prediction['reliable'] and prediction['position_m']:
                    try:
                        pixel = self.calibration.project_floor_point(prediction['position_m'], camera_id=self.state['video_id'],
                            image_size=tuple(self.state['metadata']['resolution']))
                        prediction_pixels.append({'horizon_s': prediction['horizon_s'], 'pixel': list(pixel)})
                    except CalibrationError:
                        pass
            objects.append({'id': identifier, 'label': track.label, 'confidence': track.confidence,
                'identity_kind': self.state['options']['tracker'], 'observed': True, 'box': list(track.box),
                'trail_px': [{'frame_number': point.frame_number + self.frame_offset, 'pixel': list(point.center)} for point in track.history],
                'reliable': reliable, 'reasons': [projection_error] if projection_error else list(estimate.reasons) if estimate else
                    ['capture_timestamps_unverified'] if self.calibration else ['no_verified_floor_calibration'],
                'position_m': list(estimate.observed_position_m) if estimate and not projection_error else None,
                'speed_m_s': estimate.speed_m_s if reliable else None,
                'velocity_m_s': list(estimate.velocity_m_s) if reliable else None,
                'predictions': predictions, 'prediction_pixels': prediction_pixels,
                'contact_px': list(box_bottom_center(track.box)), 'contact_basis': 'user-confirmed box-bottom floor-contact assumption' if self.calibration else 'unverified',
                'age_s': estimate.age_s if estimate else None})
        for track_id in tracking.lost_ids:
            record = self.retained.get(track_id)
            if not record:
                continue
            estimator = self.estimators.get(record['id'])
            estimate = estimator.estimate(timestamp) if estimator else None
            risk_objects.append(RiskObject(record['id'], record['label'], estimate,
                self.state['options']['position_uncertainty_m'], self.state['options']['velocity_uncertainty_m_s']))
            objects.append({**record, 'observed': False, 'reliable': False, 'box': None, 'trail_px': [],
                'position_m': None, 'velocity_m_s': None, 'speed_m_s': None, 'predictions': [], 'prediction_pixels': [],
                'reasons': ['tracking_observation_missing'], 'age_s': estimate.age_s if estimate else None})
        for track_id in tracking.expired_ids:
            record = self.retained.pop(track_id, None)
            if record:
                self.estimators.pop(record['id'], None)
        forklifts = sum(item.label == 'forklift' for item in risk_objects)
        people = sum(item.label == 'pedestrian' for item in risk_objects)
        if len(risk_objects) > 64 or forklifts * people > 256:
            raise ValueError('Scene exceeds the bounded laptop budget of 64 retained objects or 256 cross-class pairs. No dense-scene safety assessment was produced.')
        risk = self.engine.evaluate_scene(tuple(risk_objects), timestamp)
        for pair in risk['pairs']:
            pair['conflict_pixel'] = None
            if pair['level'] != 'UNKNOWN' and pair.get('predicted_conflict_midpoint_m'):
                try:
                    pair['conflict_pixel'] = list(self.calibration.project_floor_point(pair['predicted_conflict_midpoint_m'],
                        camera_id=self.state['video_id'], image_size=tuple(self.state['metadata']['resolution'])))
                except CalibrationError:
                    pass
        for obj in objects:
            obj['motion_state'] = motion_state(obj)
        counts = self.counts.update(objects, risk['pairs'])
        worker_risks = []
        for obj in objects:
            if obj['label'] == 'pedestrian' and obj['observed']:
                pairs = [pair for pair in risk['pairs'] if pair['pedestrian_id'] == obj['id']]
                levels = [pair['level'] for pair in pairs]
                level = 'HIGH' if 'HIGH' in levels else 'UNKNOWN' if not levels or 'UNKNOWN' in levels else 'CAUTION' if 'CAUTION' in levels else 'LOW'
                worker_risks.append({'worker_id': obj['id'], 'level': level, 'hazard_ids': [pair['hazard_id'] for pair in pairs],
                                     'reasons': list(dict.fromkeys(reason for pair in pairs for reason in pair['reasons']))})
        return {'session_id': self.state['id'], 'video_id': self.state['video_id'], 'frame_number': number,
            'timestamp_s': timestamp, 'source_kind': 'recorded_video', 'objects': objects,
            'counts': counts, 'worker_risks': worker_risks, 'scene_index': self.scene_index,
            'detections': [asdict(item) for item in detection.detections], 'risk': risk,
            'calibration_version': self.state['calibration']['version'] if self.calibration else None,
            'calibration_provenance': 'user_measured_unverified' if self.calibration else 'uncalibrated',
            'inference_ms': detection.inference_ms, 'tracking_ms': tracking.tracking_ms,
            'image_url': f"/api/cctv/sessions/{self.state['id']}/frames/{number}.jpg",
            'scope': 'Recorded assessment at this capture timestamp; not a live safety signal'}


class IncidentRecorder:
    """Record transitions, suppress repeated frame warnings and retain exact-frame evidence references."""

    def __init__(self, store, state):
        """Maintain only this session's pair signatures and five-second duplicate cooldowns."""
        self.store, self.state = store, state
        self.previous = {}
        self.last_recorded = {}

    def record(self, payload, frame):
        """Persist significant pair/coverage changes, never convert confidence into an accident probability."""
        assessments = payload['risk']['pairs'] or [{'level': payload['risk']['level'], 'reasons': payload['risk']['reasons'],
                                                 'forklift_id': None, 'pedestrian_id': None}]
        for assessment in assessments:
            key = (assessment['forklift_id'], assessment['pedestrian_id'])
            signature = (assessment['level'], tuple(assessment['reasons']))
            if self.previous.get(key) == signature:
                continue
            self.previous[key] = signature
            cooldown = (*key, signature)
            if payload['timestamp_s'] - self.last_recorded.get(cooldown, -math.inf) < 5:
                continue
            self.last_recorded[cooldown] = payload['timestamp_s']
            level = assessment['level']
            description = ('Potential footprint conflict' if level == 'HIGH' else 'Predicted proximity' if level == 'CAUTION'
                           else 'Assessment unavailable' if level == 'UNKNOWN' else 'No modelled conflict within horizon')
            confidence = [item['confidence'] for item in payload['objects'] if item['id'] in key and item['observed']]
            identifier = uuid.uuid4().hex
            event = {'id': identifier, 'session_id': self.state['id'], 'video_id': self.state['video_id'],
                'filename': self.state['filename'], 'created_utc': utc_now(), 'frame_number': payload['frame_number'],
                'timestamp_s': payload['timestamp_s'], 'worker_id': assessment['pedestrian_id'],
                'forklift_id': assessment['forklift_id'], 'classification': description, 'risk_level': level,
                'hazard_id': assessment.get('hazard_id', assessment['forklift_id']),
                'hazard_category': assessment.get('hazard_category', 'scene_coverage'), 'zone_id': assessment.get('zone_id'),
                'assessment': assessment, 'reliability': 'unavailable' if level == 'UNKNOWN' else 'conditional on unverified user calibration and model assumptions',
                'minimum_detection_confidence': min(confidence) if confidence else None,
                'confidence_scope': 'detector scores only, not event confidence or accident probability',
                'observed_object_ids': [item['id'] for item in payload['objects'] if item['observed']],
                'evidence_url': f'/api/cctv/incidents/{identifier}/evidence.jpg',
                'calibration_version': payload['calibration_version']}
            self.store.save_incident(event, evidence_image(frame, payload))


class CCTVJobs:
    """Run one bounded background job with independent model/tracker resources and cooperative cancellation."""

    def __init__(self, store, *, detector_factory=create_detector, tracker_factory=create_tracker, prepare_runtime=True):
        """Inject model boundaries for tests without model downloads; production uses existing custom YOLO weights."""
        self.store = store
        self.detector_factory, self.tracker_factory = detector_factory, tracker_factory
        self.prepare_runtime = prepare_runtime
        self.lock = threading.Lock()
        self.worker = None
        self.stop = threading.Event()
        self.active_id = None

    def start(self, video_id, options):
        """Reject concurrent CPU analysis and create a separate immutable session for every new run."""
        with self.lock:
            if self.worker and self.worker.is_alive():
                raise RuntimeError('Another analysis is running. Cancel it or wait for completion.')
            self.store.check_space()
            state = self.store.create_session(video_id, options)
            self.stop = threading.Event()
            self.active_id = state['id']
            self.worker = threading.Thread(target=self._run, args=(state, self.stop), daemon=True, name='FactoryShield-CCTV')
            self.worker.start()
            return self.store.session(state['id'])

    def _run(self, state, stop):
        """Decode consecutively, infer once, persist matching evidence, update measured throughput and release on every exit."""
        capture = None
        detector = tracker = None
        started = perf_counter()
        last_progress_saved = started
        try:
            state['status'] = 'processing'
            self.store.save_session(state)
            if self.prepare_runtime:
                prepare_offline_runtime(self.store.root)
            weights = self.store.root / 'models/factoryshield_phase2e_best.pt'
            if self.prepare_runtime:
                weights, model_record = resolve_registered_model(self.store.root, state['options'].get('model_id', 'v1'))
                state['model_version'] = model_record
                state['inference_backend'] = model_record['backend']
                with weights.open('rb') as source:
                    state['model_sha256'] = hashlib.file_digest(source, 'sha256').hexdigest()
                state['model_name'] = model_record['name']
            else:
                state['model_name'] = 'Injected test detector; not production YOLO inference'
            detector = self.detector_factory(str(weights), state['options']['confidence'], 'cpu', state['options']['image_size'])
            if self.prepare_runtime:
                from factoryshield.industrial import canonical_class

                expected = {canonical_class(label) for label in model_record['classes']}
                if set(detector.supported_classes) != expected:
                    raise ValueError('Model class support differs from its verified registry declaration.')
                state['supported_classes'] = sorted(expected)
            tracker_config = TrackerConfig(high_confidence=state['options']['track_high_confidence'],
                low_confidence=state['options']['track_low_confidence'], new_track_confidence=state['options']['track_new_confidence'])
            tracker = self.tracker_factory(state['options']['tracker'], tracker_config)
            timestamps = self.store.timestamps(state['video_id'])
            analyzer, recorder = FrameAnalyzer(state, timestamps), IncidentRecorder(self.store, state)
            cuts = CameraCutDetector()
            segment_start = 0
            capture = VideoStream(self.store.source_path(state['video_id']))
            for number in range(1, state['total_frames'] + 1):
                if stop.is_set():
                    break
                if number % 24 == 1:
                    self.store.check_space(2 * 1024 ** 2)
                frame = capture.read()
                if frame is None:
                    raise ValueError(f'Decoding stopped unexpectedly at frame {number}. Retained analysis is partial.')
                if cuts.update(frame):
                    tracker.reset()
                    analyzer.camera_cut(number)
                    segment_start = number - 1
                    state['camera_cuts'] = state.get('camera_cuts', []) + [number]
                detection = detector.detect(frame)
                if stop.is_set():
                    break
                timestamp = timestamps[number - 1]
                tracking = tracker.update(detection.detections, number - segment_start, timestamp)
                payload = analyzer.analyze(detection, tracking, number)
                self.store.save_frame(state['id'], number, frame, payload)
                recorder.record(payload, frame)
                elapsed = perf_counter() - started
                throughput = number / elapsed
                level = payload['risk']['level']
                state['risk_frames'][level] = state['risk_frames'].get(level, 0) + 1
                state.update(processed_frames=number, progress=number / state['total_frames'], throughput_fps=throughput,
                    inference_ms=detection.inference_ms, eta_s=(state['total_frames'] - number) / throughput)
                state['valid_tracking_observations'] += sum(item['observed'] for item in payload['objects'])
                state['reliable_motion_observations'] += sum(item['reliable'] for item in payload['objects'])
                state['latest_counts'] = payload['counts']
                if number == 1 or number == state['total_frames'] or perf_counter() - last_progress_saved >= .25:
                    self.store.save_session(state)
                    last_progress_saved = perf_counter()
            state.update(status='cancelled' if stop.is_set() else 'completed', partial=stop.is_set(), eta_s=None,
                         completed_utc=utc_now(), elapsed_s=perf_counter() - started)
        except Exception:
            logging.getLogger(__name__).exception('CCTV analysis failed for session %s', state['id'])
            state.update(status='error', error='Analysis could not finish. Retained evidence is partial; check the server log before retrying.', partial=True, eta_s=None)
        finally:
            if capture is not None:
                capture.release()
            if tracker is not None:
                try:
                    tracker.reset()
                except Exception:
                    logging.getLogger(__name__).exception('Tracker cleanup failed for session %s', state['id'])
                    state.update(status='error', error='Analysis cleanup could not finish. Check the server log.', partial=True)
            detector = tracker = None
            self.store.save_session(state)

    def cancel(self, identifier):
        """Signal cancellation without blocking the HTTP thread on an in-flight inference call."""
        with self.lock:
            state = self.store.session(identifier)
            if self.active_id == identifier and self.worker and self.worker.is_alive():
                self.stop.set()
                state['status'] = 'cancelling'
                self.store.save_session(state)
            return state

    def delete_video(self, identifier):
        """Refuse deletion while this source owns an active analysis; never delete data used by a worker."""
        with self.lock:
            if self.worker and self.worker.is_alive():
                raise RuntimeError('Cancel processing and wait for the worker to stop before archive cleanup.')
            self.store.delete_video(identifier)

    def close(self):
        """Cooperatively stop the worker and wait for capture/database cleanup on server shutdown."""
        self.stop.set()
        if self.worker and self.worker.is_alive():
            self.worker.join(timeout=15)
