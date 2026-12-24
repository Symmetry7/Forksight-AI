"""Score stored oracle/V1 tracking with the official HOTA, CLEAR and Identity implementations."""

import argparse
import json
from pathlib import Path

from factoryshield.research_dataset import write_json
from factoryshield.research_tracking import official_metrics, serializable
from factoryshield.artifacts import file_sha256


def main():
    """Use existing immutable detector caches and tracking outputs; do not rerun or retune either model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tracking', type=Path, required=True)
    parser.add_argument('--cache', type=Path, default=Path('outputs/supplied-cctv-2026-12-22/cache'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    for path in sorted(args.tracking.glob('CCTV_720p_no_text-*.json')):
        stored = json.loads(path.read_text(encoding='utf8'))
        if file_sha256(args.cache / path.name) != stored['cache_sha256']:
            raise ValueError('Tracking outputs do not match the frozen detection/GT cache.')
        sequence = json.loads((args.cache / path.name).read_text(encoding='utf8'))
        for row in stored['tracking']:
            metrics = serializable(official_metrics(sequence, row['predictions']))
            results.append({'sequence': sequence['name'], 'tracker': row['tracker'], 'input': row['input_condition'],
                            'metrics': metrics, 'real_accuracy_available': False})
    write_json(args.output / 'results.json', {'implementation': 'TrackEval 1.3.0', 'role': 'synthetic development regression',
        'scope': 'Class-isolated visible boxes; no MOTChallenge ignore-region preprocessing or real GT claims', 'results': results})
    print(f'Official metrics computed for {len(results)} sequence/input/tracker combinations.')


if __name__ == '__main__':
    main()
