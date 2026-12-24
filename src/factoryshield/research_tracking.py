"""Bridge verified sequence boxes to official TrackEval metrics without reimplementing HOTA."""

from collections import defaultdict
from importlib.metadata import version

import numpy as np

from factoryshield.detection import TARGET_LABELS
from factoryshield.diagnostics import spatial_matches
from factoryshield.tracking_evaluation import overlap_matrix, validate_sequence


def metric_input(sequence, predictions, label):
    """Remap per-sequence IDs contiguously and preserve every GT frame, including empty frames."""
    validate_sequence(sequence)
    if sequence['kind'] == 'detections_only' or len(predictions) != len(sequence['frames']):
        raise ValueError('Complete annotated sequence and aligned predictions required.')
    targets = [[item for item in frame['ground_truth'] if TARGET_LABELS[item['label']] == label] for frame in sequence['frames']]
    outputs = [[item for item in frame if TARGET_LABELS[item['label']] == label] for frame in predictions]
    truth_ids = {identifier: index for index, identifier in enumerate(sorted({item['id'] for frame in targets for item in frame}))}
    output_ids = {identifier: index for index, identifier in enumerate(sorted({item['id'] for frame in outputs for item in frame}))}
    return {'num_timesteps': len(targets), 'num_gt_ids': len(truth_ids), 'num_tracker_ids': len(output_ids),
        'num_gt_dets': sum(map(len, targets)), 'num_tracker_dets': sum(map(len, outputs)),
        'gt_ids': [np.asarray([truth_ids[item['id']] for item in frame], dtype=int) for frame in targets],
        'tracker_ids': [np.asarray([output_ids[item['id']] for item in frame], dtype=int) for frame in outputs],
        'similarity_scores': [overlap_matrix(truth, output) for truth, output in zip(targets, outputs)]}


def temporal_coverage(sequence, predictions, label):
    """Measure visible-GT matching gaps with capture timestamps; never count inferred occlusion positions as observations."""
    histories = defaultdict(list)
    for frame, outputs in zip(sequence['frames'], predictions):
        truth = [item for item in frame['ground_truth'] if TARGET_LABELS[item['label']] == label]
        outputs = [item for item in outputs if TARGET_LABELS[item['label']] == label]
        matched = {index for index, _ in spatial_matches(truth, outputs)}
        for index, item in enumerate(truth):
            histories[item['id']].append((frame['frame'], frame['timestamp_s'], index in matched))
    records = []
    for identifier, observations in histories.items():
        first = next((timestamp for _, timestamp, matched in observations if matched), None)
        gap_start, longest, reacquisitions = None, 0.0, []
        previously_matched = False
        previous_number, previous_timestamp = None, None
        for number, timestamp, matched in observations:
            if previous_number is not None and number != previous_number + 1:
                if gap_start is not None:
                    longest = max(longest, previous_timestamp - gap_start)
                gap_start = None
                previously_matched = False
            if not matched and gap_start is None:
                gap_start = timestamp
            if matched:
                if gap_start is not None:
                    longest = max(longest, timestamp - gap_start)
                    if previously_matched:
                        reacquisitions.append(timestamp - gap_start)
                gap_start = None
                previously_matched = True
            previous_number, previous_timestamp = number, timestamp
        if gap_start is not None:
            longest = max(longest, observations[-1][1] - gap_start)
        records.append({'id': identifier, 'initiation_delay_s': first - observations[0][1] if first is not None else None,
            'coverage': sum(matched for _, _, matched in observations) / len(observations),
            'longest_visible_gt_miss_span_s': longest, 'reacquisition_delays_s': reacquisitions,
            'gap_definition': 'First unmatched visible-GT timestamp to recovery/end; excludes any unannotated visibility claims.'})
    return records


def official_metrics(sequence, predictions):
    """Calculate HOTA across IoU thresholds and CLEAR/Identity at .5 using the pinned reference implementation."""
    if version('trackeval') != '1.3.0':
        raise RuntimeError('Use reviewed TrackEval 1.3.0 for reproducible research scoring.')
    import trackeval
    metrics = {'HOTA': trackeval.metrics.HOTA(), 'CLEAR': trackeval.metrics.CLEAR({'THRESHOLD': .5, 'PRINT_CONFIG': False}),
               'Identity': trackeval.metrics.Identity({'THRESHOLD': .5, 'PRINT_CONFIG': False})}
    result = {}
    for label in ('pedestrian', 'forklift'):
        data = metric_input(sequence, predictions, label)
        result[label] = {name: metric.eval_sequence(data) for name, metric in metrics.items()}
        result[label]['temporal_coverage'] = temporal_coverage(sequence, predictions, label)
    return result


def serializable(value):
    """Convert NumPy reference metric outputs to strict JSON-compatible values."""
    if isinstance(value, dict):
        return {key: serializable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [serializable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value
