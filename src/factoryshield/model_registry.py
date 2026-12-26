"""Local, hash-pinned model versions; no weight download or automatic promotion."""

import json
from pathlib import Path

from factoryshield.artifacts import file_sha256
from factoryshield.industrial import canonical_class


def catalog(root):
    """Expose model readiness without loading a network or revealing an absolute local path."""
    root = Path(root).resolve()
    path = root / 'configs/model_registry.json'
    if not path.is_file():
        return []
    registry = json.loads(path.read_text(encoding='utf8'))
    if registry.get('default') != 'v1':
        raise ValueError('V1 remains the default until explicit comparative promotion review.')
    records = []
    identifiers = set()
    for item in registry['models']:
        weights = (root / item['path']).resolve()
        if (not weights.is_relative_to(root / 'models') or item['id'] in identifiers
                or not item['classes'] or any(canonical_class(label) is None for label in item['classes'])
                or len({canonical_class(label) for label in item['classes']}) != len(item['classes'])
                or (item['id'] == 'v1' and item['classes'] != ['person', 'forklift'])
                or item['backend'] != 'pytorch-cpu'):
            raise ValueError('Invalid model registry entry.')
        identifiers.add(item['id'])
        ready = weights.is_file() and bool(item['sha256']) and item['status'] in {'frozen_baseline', 'evaluated_candidate'}
        records.append({**item, 'available': ready and file_sha256(weights) == item['sha256']})
    return records


def resolve(root, identifier):
    """Verify actual checkpoint bytes before starting an analysis and freeze the registry record."""
    record = next((item for item in catalog(root) if item['id'] == identifier), None)
    if not record or not record['available']:
        raise ValueError('Requested model is missing, tampered or unavailable for verified evaluation; no automatic download.')
    path = Path(root) / record['path']
    if file_sha256(path) != record['sha256']:
        raise ValueError('Model bytes differ from the registered checkpoint hash.')
    return path, record
