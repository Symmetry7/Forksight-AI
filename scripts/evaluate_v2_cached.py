"""Separate synthetic oracle tracking from frozen V1 detector tracking using identical per-tracker inputs."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

from factoryshield.artifacts import file_sha256
from factoryshield.dashboard_pipeline import prepare_offline_runtime
from factoryshield.diagnostics import detector_metrics, filtered_sequence, forklift_diagnostics
from factoryshield.research_dataset import write_json
from factoryshield.tracking import TrackerConfig
from factoryshield.tracking_benchmark import replay_sequence


ROOT = Path(__file__).resolve().parents[1]


def evaluate(sequence):
    """Score each adapter on oracle and V1 observations without fitting thresholds to regression data."""
    oracle = deepcopy(sequence)
    for frame in oracle['frames']:
        frame['detections'] = [{'label': item['label'], 'confidence': 1.0, 'box': item['box']}
                               for item in frame['ground_truth']]
    report = {'name': sequence['name'], 'kind': sequence['kind'], 'role': 'development_regression',
        'detection': {str(threshold): detector_metrics(filtered_sequence(sequence, threshold)) for threshold in (.1, .25, .5)},
        'forklift_diagnostics': forklift_diagnostics(sequence), 'tracking': [],
        'v2': None, 'real_world_metrics': None, 'HOTA': None,
        'limitations': 'Synthetic GT; repeated/related scenes. HOTA unavailable: TrackEval not installed. V2 not trained.'}
    config = TrackerConfig(high_confidence=.25, new_track_confidence=.3)
    for condition, inputs in [('oracle_boxes', oracle), ('v1_boxes', sequence)]:
        for tracker in ('bytetrack', 'botsort'):
            result = replay_sequence(inputs, tracker, config)
            for item in result['accuracy']['per_class'].values():
                support = item['gt_detections']
                item['MOTA'] = 1 - (item['false_negatives'] + item['false_positives'] + item['id_switches']) / support if support else None
                item['track_coverage'] = item['true_positives'] / support if support else None
            report['tracking'].append({'input_condition': condition, 'tracker': tracker,
                'accuracy': result['accuracy'], 'latency': result['latency'], 'predictions': result['predictions']})
    return report


def main():
    """Replay the eight text-free scenarios only; variants never count as independent scenes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    prepare_offline_runtime(ROOT)
    summary = []
    for path in sorted((ROOT / 'outputs/supplied-cctv-2026-12-22/cache').glob('CCTV_720p_no_text-*-640.json')):
        sequence = json.loads(path.read_text(encoding='utf8'))
        report = evaluate(sequence)
        report['cache_sha256'] = file_sha256(path)
        write_json(args.output / path.name, report)
        summary.append({'name': report['name'], 'detection': report['detection'],
            'tracking': [{key: value for key, value in row.items() if key != 'predictions'} for row in report['tracking']]})
    write_json(args.output / 'summary.json', summary)
    print(f'Evaluated {len(summary)} synthetic scenarios; real accuracy and V2 accuracy remain unavailable.')


if __name__ == '__main__':
    main()
