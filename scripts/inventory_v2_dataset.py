"""Inventory the frozen small corpus for exhaustive review without silently certifying its labels."""

import argparse
from collections import Counter
import json
from pathlib import Path

from factoryshield.artifacts import file_sha256
from factoryshield.research_dataset import write_json


ROOT = Path(__file__).resolve().parents[1]


def main():
    """Produce a pending human-review manifest, actual class totals and an explicit missing-coverage matrix."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    base = ROOT / 'data/baseline/factoryshield_yolo11n_v1'
    original = json.loads((base / 'manifest.json').read_text(encoding='utf8'))
    records, counts = [], Counter()
    for item in original['files']:
        if file_sha256(base / item['image']) != item['image_sha256'] or file_sha256(base / item['label']) != item['label_sha256']:
            raise ValueError('Frozen baseline dataset integrity mismatch.')
        for line in (base / item['label']).read_text().splitlines():
            if line.strip():
                counts[('person', 'forklift')[int(line.split()[0])]] += 1
        records.append({'id': f'ppe-{item["source_index"]}', 'image': item['image'], 'annotation': item['label'],
            'source_id': 'construction_ppe_local_release', 'format': 'yolo', 'source_names': ['person', 'forklift'],
            'class_mapping': {'person': 'person', 'forklift': 'forklift'}, 'provenance': 'unknown',
            'group_keys': ['construction_ppe_unresolved_capture_groups'], 'reviewed': False, 'reviewer': '',
            'exhaustive_classes': [], 'unseen_source_verified': False, 'coverage_tags': [],
            'original_split': item['split']})
    write_json(args.output / 'review_manifest.json', {'source_root': str(base), 'near_duplicate_distance': 4,
        'sources': [{'id': 'construction_ppe_local_release', 'url': 'https://docs.ultralytics.com/datasets/detect/construction-ppe',
            'publisher': 'Ultralytics', 'license': 'CC BY 4.0', 'use_approved': True,
            'archive_sha256': original['source_archive_sha256'], 'provenance': 'mixed at collection level; local image-level provenance unknown'}],
        'images': records})
    taxonomy = json.loads((ROOT / 'configs/v2_taxonomy.json').read_text())
    write_json(args.output / 'coverage_report.json', {'reviewed_images': 0, 'pending_images': len(records),
        'coverage': {f'{axis}:{value}': {'verified_count': 0, 'status': 'not exhaustively reviewed'}
                     for axis, values in taxonomy['coverage_axes'].items() for value in values}})
    write_json(args.output / 'baseline_inventory.json', {'images': len(records), 'instances': dict(counts),
        'source_manifest_sha256': file_sha256(base / 'manifest.json'), 'raw_and_prepared_baseline_unchanged': True,
        'review_status': 'Pending exhaustive V2 review; numerical prior corrections do not certify all missing boxes.'})
    print({'images': len(records), 'instances': dict(counts), 'verified_v2_images': 0})


if __name__ == '__main__':
    main()
