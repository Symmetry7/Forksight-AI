"""Audit user-supplied archives and evaluate local weights without training or downloading anything."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
from time import perf_counter
import zipfile

import cv2
import numpy as np

from factoryshield.dashboard_pipeline import prepare_offline_runtime
from factoryshield.detection import create_detector, draw_detections
from factoryshield.diagnostics import detector_metrics, filtered_sequence, precision_recall
from factoryshield.tracking import TrackerConfig
from factoryshield.tracking_benchmark import replay_sequence
from factoryshield.tracking_evaluation import finalize_identity


ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ('CCTV_720p_no_text', 'CCTV_720p', 'Clean_1080p')


def digest(path):
    """Hash original bytes in bounded chunks for provenance and exact duplicate detection."""
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def write_json(path, value):
    """Persist strict JSON reports and caches without silently serializing invalid measurements."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf8')


def extract_checked(archive_path, destination):
    """Reject traversal, symlinks, encrypted/oversized entries and CRC failures before private extraction."""
    destination.mkdir(parents=True, exist_ok=True)
    records = []
    with zipfile.ZipFile(archive_path) as archive:
        entries = archive.infolist()
        expanded = sum(item.file_size for item in entries)
        if len(entries) > 200 or expanded > 500 * 1024 ** 2:
            raise ValueError('Archive exceeds this bounded experiment budget.')
        if shutil.disk_usage(destination).free - expanded < 2 * 1024 ** 3:
            raise ValueError('Insufficient disk headroom for extraction.')
        for item in entries:
            member = PurePosixPath(item.filename.replace('\\', '/'))
            if (member.is_absolute() or '..' in member.parts or ':' in item.filename
                    or (item.external_attr >> 16) & 0o170000 == 0o120000 or item.flag_bits & 1):
                raise ValueError(f'Unsafe archive entry: {item.filename!r}')
            target = (destination / Path(*member.parts)).resolve()
            if not target.is_relative_to(destination.resolve()):
                raise ValueError('Archive target escaped the experiment directory.')
            if item.is_dir():
                continue
            if target.suffix.casefold() not in ('.mp4', '.csv', '.txt'):
                raise ValueError('Unexpected archive file type.')
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(target.suffix + '.part')
            try:
                with archive.open(item) as source, temporary.open('wb') as output:
                    shutil.copyfileobj(source, output, length=1024 ** 2)
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
            records.append({'path': str(target.relative_to(destination)), 'bytes': target.stat().st_size, 'sha256': digest(target)})
    return {'archive': str(archive_path), 'sha256': digest(archive_path), 'expanded_bytes': expanded,
            'crc': 'All extracted entries read fully and CRC-checked by zipfile', 'files': records}


def reference_boxes(root, variant, clip_id, convention='body'):
    """Map synthetic visible boxes to both person subclasses; optionally union the forklift with its payload."""
    filename = 'boxes_1080p.csv' if variant == 'Clean_1080p' else 'boxes_720p.csv'
    frames = defaultdict(list)
    with (root / 'reference' / filename).open(encoding='utf-8-sig', newline='') as source:
        for row in csv.DictReader(source):
            if row['clip_id'] != clip_id:
                continue
            frames[int(row['frame'])].append({'id': int(row['track_id']), 'label': row['class'],
                'box': [int(row[key]) for key in ('x1', 'y1', 'x2', 'y2')]})
    for items in frames.values():
        payloads = [item['box'] for item in items if item['label'] == 'payload']
        for item in items:
            if item['label'] in ('pedestrian', 'operator'):
                item['label'] = 'pedestrian'
            elif item['label'] == 'forklift' and convention == 'body_and_payload':
                for box in payloads:
                    item['box'] = [min(item['box'][0], box[0]), min(item['box'][1], box[1]),
                                   max(item['box'][2], box[2]), max(item['box'][3], box[3])]
    return {frame: [item for item in items if item['label'] in ('pedestrian', 'forklift')] for frame, items in frames.items()}


def summary(values):
    """Summarize measured inference calls without confusing warm latency with complete workflow throughput."""
    return {'count': len(values), 'mean_ms': float(np.mean(values)), 'median_ms': float(np.median(values)),
            'p95_ms': float(np.percentile(values, 95))} if values else None


def analyze_video(path, detector, output, annotated_root=None, variant=None):
    """Decode every frame once, cache actual model boxes and save annotated early/middle/late inspection frames."""
    cache = output / 'cache' / f'{path.parent.name}-{path.stem}-{detector.image_size}.json'
    source_hash = digest(path)
    weights_hash = digest(ROOT / 'models/factoryshield_phase2e_best.pt')
    annotation_hash = digest(annotated_root / 'reference' / ('boxes_1080p.csv' if variant == 'Clean_1080p' else 'boxes_720p.csv')) if annotated_root else None
    if cache.is_file():
        sequence = json.loads(cache.read_text(encoding='utf8'))
        if (sequence['source_video_sha256'] == source_hash and sequence['weights_sha256'] == weights_hash
                and sequence.get('source_gt_sha256') == annotation_hash
                and sequence['detector'] == {'confidence': .1, 'image_size': detector.image_size, 'device': 'cpu'}):
            sequence['kind'] = 'synthetic' if annotated_root else 'detections_only'
            write_json(cache, sequence)
            return sequence
        raise ValueError('Existing cache provenance differs; use a new output directory.')
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f'Video could not open: {path.name}')
    fps = capture.get(cv2.CAP_PROP_FPS)
    width, height = round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    expected = round(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    truth = reference_boxes(annotated_root, variant, path.stem) if annotated_root else None
    sequence = {'schema_version': 1, 'kind': 'synthetic' if truth is not None else 'detections_only',
        'name': f'{path.parent.name}/{path.name}', 'fps': fps, 'width': width, 'height': height,
        'source_video_sha256': source_hash, 'weights_sha256': weights_hash,
        'source_gt_sha256': annotation_hash,
        'detector': {'confidence': .1, 'image_size': detector.image_size, 'device': 'cpu'}, 'frames': []}
    latencies, points = [], []
    started = perf_counter()
    try:
        while True:
            success, frame = capture.read()
            if not success:
                break
            index = len(sequence['frames'])
            if index >= 18000 or frame.shape[:2] != (height, width):
                raise ValueError('Unbounded video or changing dimensions.')
            result = detector.detect(frame)
            latencies.append(result.inference_ms)
            timestamp = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if points and timestamp <= points[-1] or not np.isfinite(timestamp):
                raise ValueError('Non-monotonic decoder timestamps: do not silently invent timing.')
            points.append(timestamp)
            record = {'frame': index + 1, 'source_frame': index, 'timestamp_s': timestamp,
                      'detections': [asdict(item) for item in result.detections]}
            if truth is not None:
                record['ground_truth'] = truth.get(index, [])
            sequence['frames'].append(record)
            if index in {0, expected // 2, expected - 1}:
                image = draw_detections(frame, tuple(item for item in result.detections if item.confidence >= .25))
                if truth is not None:
                    for item in truth.get(index, []):
                        left, top, right, bottom = item['box']
                        cv2.rectangle(image, (left, top), (right, bottom), (230, 210, 255), 1)
                preview = output / 'previews' / f'{path.parent.name}-{path.stem}-{detector.image_size}-{index:04}.jpg'
                preview.parent.mkdir(exist_ok=True)
                cv2.imwrite(str(preview), image)
    finally:
        capture.release()
    if len(points) != expected or truth is not None and set(truth) != set(range(expected)):
        raise ValueError('Decoded frame count or synthetic annotation coverage mismatch.')
    sequence['timing'] = {'scope': 'Sequential decode + inference + sparse preview writes; excludes model loading, cache serialization and tracking',
        'elapsed_s': perf_counter() - started, 'inference': summary(latencies), 'decoded_frames': len(points),
        'decoder_timebase': 'OpenCV presentation timestamps, monotonic', 'reported_fps': fps}
    sequence['timing']['throughput_fps'] = len(points) / sequence['timing']['elapsed_s']
    counts = Counter(item['label'] for record in sequence['frames'] for item in record['detections'] if item['confidence'] >= .25)
    sequence['observed_at_025'] = dict(counts)
    write_json(cache, sequence)
    print(f'{sequence["name"]}: {len(points)} frames, {counts}, {sequence["timing"]["throughput_fps"]:.2f} decode+detect FPS', flush=True)
    return sequence


def evaluate(sequence, root, variant):
    """Score fixed thresholds and ByteTrack with supplied synthetic IDs; never score unlabeled real recordings."""
    result = {'detection': {}, 'tracking': {}, 'alternate_forklift_box_convention': {}}
    for threshold in (.1, .25, .5):
        result['detection'][str(threshold)] = detector_metrics(filtered_sequence(sequence, threshold))
    config = TrackerConfig(high_confidence=.25, new_track_confidence=.3)
    replay = replay_sequence(filtered_sequence(sequence, .1), 'bytetrack', config)
    result['tracking'] = replay
    alternate = reference_boxes(root, variant, Path(sequence['name']).stem, 'body_and_payload')
    changed = {**sequence, 'frames': [{**frame, 'ground_truth': alternate[frame['source_frame']]} for frame in sequence['frames']]}
    result['alternate_forklift_box_convention'] = detector_metrics(filtered_sequence(changed, .25))
    return result


def aggregate_results(report):
    """Sum counts within each variant only, retaining paired-scene dependence and distinct detector/tracker scopes."""
    groups = {}
    for group in ('videos', *VARIANTS):
        rows = [item for item in report['videos'] if item['name'].split('/')[0] == group]
        frames = sum(item['timing']['decoded_frames'] for item in rows)
        elapsed = sum(item['timing']['elapsed_s'] for item in rows)
        result = {'videos': len(rows), 'frames': frames, 'decode_detection_fps': frames / elapsed,
                  'detection': {}, 'tracking': {}}
        for threshold in ('0.1', '0.25', '0.5'):
            if group == 'videos':
                break
            result['detection'][threshold] = {}
            for label in ('pedestrian', 'forklift'):
                metrics = [item['evaluation']['detection'][threshold]['per_class'][label] for item in rows]
                result['detection'][threshold][label] = precision_recall({key: sum(item[key] for item in metrics)
                    for key in ('true_positives', 'false_positives', 'false_negatives')})
        if group != 'videos':
            for label in ('pedestrian', 'forklift'):
                metrics = [item['evaluation']['tracking']['accuracy']['per_class'][label] for item in rows]
                result['tracking'][label] = finalize_identity({key: sum(item[key] for item in metrics)
                    for key in ('IDTP', 'IDFP', 'IDFN', 'id_switches', 'fragmentations')})
        groups[group] = result
    return groups


def main():
    """Run a predeclared, exhaustive small-archive test and keep all source files and earlier benchmarks unchanged."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--real-archive', type=Path, default=Path.home() / 'Downloads/Real-Factory-CCTV.zip',
                        help='Supply the authorized local real-footage archive path; the Downloads default is only a convenience.')
    parser.add_argument('--synthetic-archive', type=Path, default=Path.home() / 'Downloads/Synthetic-CCTV-Test-Set.zip',
                        help='Supply the authorized local synthetic archive path; nothing is downloaded automatically.')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/supplied-cctv-2026-12-22')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    real_root, synthetic_root = args.output / 'sources/real', args.output / 'sources/synthetic'
    report = {'policy': {'use': 'Evaluation only; no training, threshold optimization or downloads',
        'thresholds': [.1, .25, .5], 'primary_threshold': .25, 'image_size': 640,
        'person_ground_truth': 'pedestrian AND seated operator; payload is not a person',
        'forklift_ground_truth': 'body-only primary; body+payload sensitivity also reported',
        'split': 'All supplied clips evaluated; camera/scene variants and related real clips are NOT independent samples',
        'limitations': ['No real boxes or IDs: real accuracy and IDF1 unavailable',
            'Scripted synthetic alert flags are not independently measured collision labels',
            'No floor calibration: application metric risks must remain UNKNOWN',
            'Synthetic asset license/provenance not independently specified; local testing only, no redistribution']},
        'archives': [extract_checked(args.real_archive, real_root), extract_checked(args.synthetic_archive, synthetic_root)], 'videos': []}
    with (real_root / 'index.csv').open(encoding='utf-8-sig', newline='') as source:
        for row in csv.DictReader(source):
            if digest(real_root / row['path']) != row['sha256']:
                raise ValueError('Real footage differs from the supplied index hash.')
    prepare_offline_runtime(ROOT)
    model_started = perf_counter()
    detector = create_detector(str(ROOT / 'models/factoryshield_phase2e_best.pt'), confidence=.1, device='cpu', image_size=640)
    report['model_load_s'] = perf_counter() - model_started
    detector.detect(np.zeros((720, 1280, 3), dtype=np.uint8))
    for path in sorted((real_root / 'videos').glob('*.mp4')):
        sequence = analyze_video(path, detector, args.output)
        report['videos'].append({key: value for key, value in sequence.items() if key != 'frames'})
        write_json(args.output / 'report.json', report)
    for variant in VARIANTS:
        for path in sorted((synthetic_root / variant).glob('*.mp4')):
            sequence = analyze_video(path, detector, args.output, synthetic_root, variant)
            record = {key: value for key, value in sequence.items() if key != 'frames'}
            record['evaluation'] = evaluate(sequence, synthetic_root, variant)
            report['videos'].append(record)
            write_json(args.output / 'report.json', report)
    report['summary'] = aggregate_results(report)
    write_json(args.output / 'report.json', report)
    print(f'Completed {len(report["videos"])} videos. Report: {args.output / "report.json"}', flush=True)


if __name__ == '__main__':
    main()
