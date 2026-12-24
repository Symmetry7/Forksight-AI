"""Reproduce V1 misses and profile the actual archival job in a new private directory."""

import argparse
from collections import defaultdict
from dataclasses import asdict
from functools import wraps
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import shutil
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np
import psutil

from factoryshield.cctv_analysis import CCTVJobs, FrameAnalyzer, IncidentRecorder
from factoryshield.cctv_api import AnalysisOptions
from factoryshield.cctv_store import CCTVStore
from factoryshield.dashboard_pipeline import prepare_offline_runtime
from factoryshield.detection import create_detector, draw_detections
from factoryshield.tracking import TrackerConfig, create_tracker
from factoryshield.video_stream import VideoStream


ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    """Identify immutable input bytes without loading a checkpoint."""
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    """Save finite, readable experimental evidence."""
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf8')


def summarize(values):
    """Report independent latency samples in milliseconds, including cold calls."""
    return {'count': len(values), 'total_ms': sum(values), 'median_ms': float(np.median(values)),
            'p95_ms': float(np.percentile(values, 95))} if values else None


def timed(function, samples):
    """Instrument a callable while preserving its result and exception behavior."""
    @wraps(function)
    def measured(*args, **kwargs):
        """Record inclusive wall time even when the wrapped call fails."""
        started = perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            samples.append((perf_counter() - started) * 1000)
    return measured


def reproduce(path, output, detector):
    """Infer every source frame and compare its post-NMS boxes with the frozen cache."""
    capture = cv2.VideoCapture(str(path))
    expected = round(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    tracker = create_tracker('bytetrack', TrackerConfig(high_confidence=.25, new_track_confidence=.3))
    records, latency = [], []
    started = perf_counter()
    try:
        while True:
            success, image = capture.read()
            if not success:
                break
            result = detector.detect(image)
            number = len(records) + 1
            timestamp = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            tracked = tracker.update(result.detections, number, timestamp)
            records.append({'frame': number, 'timestamp_s': timestamp,
                'detections': [asdict(item) for item in result.detections],
                'tracks': [asdict(item) for item in tracked.tracks], 'lost_ids': tracked.lost_ids,
                'expired_ids': tracked.expired_ids, 'inference_ms': result.inference_ms,
                'model_stage_ms': dict(detector._model.predictor.results[0].speed)})
            latency.append(result.inference_ms)
            if number in {1, expected // 2 + 1, expected}:
                preview = draw_detections(image, tuple(item for item in result.detections if item.confidence >= .25))
                cv2.imwrite(str(output / f'{path.stem}-{number:04}.jpg'), preview)
    finally:
        capture.release()
        tracker.reset()
    elapsed = perf_counter() - started
    if len(records) != expected:
        raise ValueError('Incomplete decode; baseline cannot be compared.')
    previous_path = ROOT / f'outputs/supplied-cctv-2026-12-22/cache/videos-{path.stem}-640.json'
    previous = json.loads(previous_path.read_text(encoding='utf8')) if previous_path.exists() else None
    same = previous is not None and len(previous['frames']) == len(records)
    if same:
        for old, new in zip(previous['frames'], records):
            same &= old['detections'] == json.loads(json.dumps(new['detections'])) and old['timestamp_s'] == new['timestamp_s']
    result = {'source': str(path), 'source_sha256': digest(path), 'frames': records,
        'previous_cache_sha256': digest(previous_path) if previous else None,
        'exact_prediction_and_timestamp_match': bool(same), 'scope': 'decode, detection, tracking and three preview writes; excludes model load',
        'elapsed_s': elapsed, 'fps': len(records) / elapsed, 'inference': summarize(latency),
        'forklift_detection_frames_at_025': sum(any(item['label'] == 'forklift' and item['confidence'] >= .25 for item in row['detections']) for row in records),
        'forklift_observed_track_frames': sum(any(item['label'] == 'forklift' for item in row['tracks']) for row in records),
        'real_accuracy': None, 'accuracy_unavailable_reason': 'No verified exhaustive real boxes or identities'}
    write_json(output / f'{path.stem}.json', result)
    return {key: value for key, value in result.items() if key != 'frames'}


def profile_archive(path, output):
    """Run the unchanged job/store against an isolated archive, recording inclusive stage timings."""
    store = CCTVStore(output)
    store.root = ROOT
    staged = output / 'upload.mp4'
    shutil.copyfile(path, staged)
    video = store.validate_upload(staged, path.name, 'audit-source')
    options = AnalysisOptions(video_id=video['id']).model_dump(exclude={'video_id'})
    state = store.create_session(video['id'], options)
    jobs = CCTVJobs(store)
    samples = defaultdict(list)
    patches = []
    targets = [(CCTVStore, 'check_space'), (CCTVStore, 'used_bytes'), (CCTVStore, 'save_frame'),
               (CCTVStore, 'save_session'), (CCTVStore, 'save_incident'), (VideoStream, 'read'),
               (FrameAnalyzer, 'analyze'), (IncidentRecorder, 'record')]
    import factoryshield.cctv_store as store_module
    targets.extend([(store_module, 'preview_jpeg'), (store_module, 'serialize')])
    for owner, name in targets:
        context = patch.object(owner, name, timed(getattr(owner, name), samples[name]))
        context.start()
        patches.append(context)
    try:
        jobs._run(state, jobs.stop)
    finally:
        for context in reversed(patches):
            context.stop()
    final = store.session(state['id'])
    result = {'state': final, 'inclusive_stage_timings': {key: summarize(value) for key, value in samples.items()},
        'scope': 'Actual job, decode, inference, tracking, motion/risk, JPEG, JSON, SQLite, disk; no HTTP/frontend',
        'timing_note': 'Nested inclusive stages must not be summed. Cold model load included in job elapsed.',
        'archive_bytes': store.used_bytes(), 'rss_end_mib': psutil.Process().memory_info().rss / 1024 ** 2}
    write_json(output / 'archive-profile.json', result)
    if final['status'] != 'completed':
        raise RuntimeError(final['error'])
    return result


def main():
    """Run a bounded two-clip reproduction and optional full archival profile without overwrites."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--profile', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    weights = ROOT / 'models/factoryshield_phase2e_best.pt'
    before = digest(weights)
    prepare_offline_runtime(ROOT)
    import torch
    detector = create_detector(str(weights), .1, 'cpu', 640)
    manifest = {'seed': 42, 'weight_sha256': before, 'platform': platform.platform(),
        'versions': {name: version(name) for name in ('torch', 'ultralytics', 'numpy', 'opencv-python', 'lap')},
        'cuda_available': torch.cuda.is_available(), 'threads': torch.get_num_threads(),
        'ram_bytes': psutil.virtual_memory().total, 'disk_free_bytes': shutil.disk_usage(ROOT).free,
        'model_names': detector._model.names, 'image_size': 640, 'confidence_floor': .1,
        'nms_iou': .7, 'max_det': 300, 'precision': 'FP32', 'records': []}
    for name in ('0_te10', '0_te11'):
        path = ROOT / f'outputs/supplied-cctv-2026-12-22/sources/real/videos/{name}.mp4'
        result = reproduce(path, args.output, detector)
        manifest['records'].append(result)
        print(json.dumps(result), flush=True)
    if args.profile:
        profile_archive(path, args.output)
    manifest['weight_unchanged'] = digest(weights) == before
    write_json(args.output / 'manifest.json', manifest)


if __name__ == '__main__':
    main()
