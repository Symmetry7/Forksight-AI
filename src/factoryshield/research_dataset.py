"""Review-gated, immutable-source V2 corpus conversion and scene-group partitioning."""

from collections import Counter, defaultdict
import csv
import html
import json
import math
from pathlib import Path
import random
import shutil
import xml.etree.ElementTree as ET

import cv2

from factoryshield.artifacts import file_sha256
from factoryshield.dataset import image_fingerprints
from factoryshield.industrial import ASSET_CLASSES


CLASSES = ('person', 'forklift')


def write_json(path, value):
    """Write strict JSON, which is also valid YAML for the dataset configuration."""
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf8')


def canonical_box(name, box, width, height, mapping, classes=CLASSES):
    """Convert an explicitly mapped XYXY box to canonical YOLO; never guess numeric class meanings."""
    if name not in mapping:
        raise ValueError(f'Unreviewed class mapping: {name}')
    target = mapping[name]
    if target is None:
        return None
    if target not in classes:
        raise ValueError('Map to a declared training class or explicit null only.')
    left, top, right, bottom = map(float, box)
    if (not all(math.isfinite(value) for value in (left, top, right, bottom, width, height))
            or not 0 <= left < right <= width or not 0 <= top < bottom <= height):
        raise ValueError('Nonfinite, out-of-bounds or zero-area annotation; correct manually, never clip silently.')
    return (classes.index(target), (left + right) / (2 * width), (top + bottom) / (2 * height),
            (right - left) / width, (bottom - top) / height)


def convert_labels(record, base, width, height, classes=CLASSES):
    """Read reviewed COCO XYWH, VOC one-based inclusive, or YOLO normalized source boxes."""
    path = (base / record['annotation']).resolve()
    if not path.is_relative_to(base.resolve()):
        raise ValueError('Annotation escapes source root.')
    mapping = record['class_mapping']
    boxes = []
    if record['format'] == 'coco':
        data = json.loads(path.read_text(encoding='utf8'))
        names = {item['id']: item['name'] for item in data['categories']}
        image = next(item for item in data['images'] if item['id'] == record['image_id'])
        if (image['width'], image['height']) != (width, height):
            raise ValueError('COCO dimensions differ from decoded image.')
        for item in data['annotations']:
            if item['image_id'] != record['image_id']:
                continue
            if item.get('iscrowd') or item.get('ignore'):
                raise ValueError('Crowd/ignore annotations require a verified strategy; quarantine this image.')
            left, top, box_width, box_height = item['bbox']
            boxes.append((names[item['category_id']], (left, top, left + box_width, top + box_height)))
    elif record['format'] == 'voc':
        root = ET.parse(path).getroot()
        if (int(root.findtext('size/width')), int(root.findtext('size/height'))) != (width, height):
            raise ValueError('VOC dimensions differ from decoded image.')
        for obj in root.findall('object'):
            if obj.findtext('difficult', '0') == '1':
                raise ValueError('VOC difficult objects need manual resolution, not dropped labels.')
            bounds = obj.find('bndbox')
            left, top, right, bottom = [float(bounds.findtext(key)) for key in ('xmin', 'ymin', 'xmax', 'ymax')]
            boxes.append((obj.findtext('name'), (left - 1, top - 1, right, bottom)))
    elif record['format'] == 'yolo':
        names = record['source_names']
        for line in path.read_text(encoding='utf8').splitlines():
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) != 5:
                raise ValueError('YOLO detection annotations need five fields.')
            category, center_x, center_y, box_width, box_height = map(float, fields)
            if not math.isfinite(category) or not category.is_integer() or not 0 <= category < len(names):
                raise ValueError('Invalid YOLO source class index.')
            boxes.append((names[int(category)], ((center_x - box_width / 2) * width,
                (center_y - box_height / 2) * height, (center_x + box_width / 2) * width,
                (center_y + box_height / 2) * height)))
    else:
        raise ValueError('Supported formats: coco, voc, yolo.')
    normalized = [canonical_box(name, box, width, height, mapping, classes) for name, box in boxes]
    normalized = [item for item in normalized if item is not None]
    if len(set(normalized)) != len(normalized):
        raise ValueError('Duplicate annotation boxes need manual correction.')
    return normalized


def components(records, distance=4):
    """Union scene/video/camera/facility groups and perceptual neighbors before selecting any split."""
    parents = list(range(len(records)))
    def root(index):
        """Find and compress a disjoint-set parent."""
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index
    def merge(first, second):
        """Join related records into one indivisible component."""
        parents[root(second)] = root(first)
    groups, near = {}, []
    for index, record in enumerate(records):
        for key in record['group_keys']:
            if key in groups:
                merge(index, groups[key])
            groups[key] = index
        for other in range(index):
            if (int(record['phash'], 16) ^ int(records[other]['phash'], 16)).bit_count() <= distance:
                merge(index, other)
                near.append([records[other]['id'], record['id']])
    result = defaultdict(list)
    for index in range(len(records)):
        result[root(index)].append(index)
    return list(result.values()), near


def partition(records, grouped, seed):
    """Respect explicit locked splits; reserve test only for verified unseen source components."""
    rng = random.Random(seed)
    ordered = list(grouped)
    rng.shuffle(ordered)
    sizes = Counter()
    for group in ordered:
        requested = {records[index].get('split') for index in group} - {None}
        if len(requested) > 1:
            raise ValueError('Related/near-duplicate records request conflicting splits.')
        if requested:
            split = requested.pop()
        else:
            split = 'val' if sizes['val'] < (sizes['train'] + sizes['val']) * .17647 else 'train'
        if split not in {'train', 'val', 'test'}:
            raise ValueError('Invalid split.')
        if split == 'test' and any(records[index].get('unseen_source_verified') is not True for index in group):
            raise ValueError('Independent test requires an explicit unseen-source review for every member.')
        for index in group:
            records[index]['split'] = split
        sizes[split] += len(group)
    return dict(sizes)


def prepare(manifest_path, destination, seed=42):
    """Quarantine unverified/incomplete inputs and publish a new hash-versioned corpus with audit reports."""
    manifest_path, destination = Path(manifest_path), Path(destination)
    spec = json.loads(manifest_path.read_text(encoding='utf8'))
    classes = tuple(spec.get('classes', CLASSES))
    if (not classes or len(set(classes)) != len(classes) or 'person' not in classes
            or any(label not in ('person',) + ASSET_CLASSES for label in classes)):
        raise ValueError('Declare unique supported industrial classes including person; unsupported categories cannot be trained.')
    base = (manifest_path.parent / spec['source_root']).resolve()
    sources = {item['id']: item for item in spec['sources']}
    records, rejected, exact, seen, identifiers = [], [], [], {}, set()
    if destination.resolve().is_relative_to(base) or base.is_relative_to(destination.resolve()):
        raise ValueError('Prepared destination must be separate from immutable raw sources.')
    for item in spec['images']:
        if item['id'] in identifiers:
            raise ValueError('Repeated manifest image ID.')
        identifiers.add(item['id'])
        try:
            source = sources[item['source_id']]
            if (item.get('reviewed') is not True or not item.get('reviewer')
                    or item.get('exhaustive_classes') != list(classes) or not item.get('group_keys')
                    or source.get('use_approved') is not True or not source.get('license') or not source.get('url')
                    or item.get('provenance') not in {'real', 'synthetic', 'mixed', 'unknown'}):
                raise ValueError('Missing human verification, complete declared-class coverage, grouping, provenance or source permission.')
            path = (base / item['image']).resolve()
            if not path.is_relative_to(base):
                raise ValueError('Image escapes source root.')
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError('Corrupt or unsupported image.')
            height, width = image.shape[:2]
            labels = convert_labels(item, base, width, height, classes)
            pixel_hash, perceptual = image_fingerprints(path)
            record = {**item, 'sha256': file_sha256(path), 'pixel_sha256': pixel_hash,
                'annotation_sha256': file_sha256(base / item['annotation']), 'phash': f'{perceptual:016x}',
                'width': width, 'height': height, 'labels': labels}
            if pixel_hash in seen:
                previous = records[seen[pixel_hash]]
                if previous['labels'] != labels or previous.get('split') != record.get('split'):
                    raise RuntimeError('Exact duplicate has conflicting labels or split; manual resolution required.')
                previous['group_keys'] = sorted(set(previous['group_keys'] + record['group_keys']))
                previous['unseen_source_verified'] = previous.get('unseen_source_verified', False) and record.get('unseen_source_verified', False)
                exact.append({'kept': previous['id'], 'removed': item['id']})
                continue
            seen[pixel_hash] = len(records)
            records.append(record)
        except (ValueError, KeyError, OSError, StopIteration, ET.ParseError) as error:
            rejected.append({'id': item['id'], 'reason': str(error)})
    grouped, near = components(records, spec.get('near_duplicate_distance', 4))
    counts = partition(records, grouped, seed)
    required_bytes = sum((base / item['image']).stat().st_size for item in records)
    if shutil.disk_usage(destination.parent if destination.parent.exists() else manifest_path.parent).free < required_bytes * 2 + 2 * 1024 ** 3:
        raise ValueError('Insufficient space for corpus and previews with 2 GiB reserve.')
    destination.mkdir(parents=True, exist_ok=False)
    distribution = Counter()
    coverage = Counter()
    files, preview_cards = [], []
    for index, item in enumerate(records):
        split = item['split']
        stem = f'{index:06d}-{item["sha256"][:12]}'
        relative = Path('images') / split / (stem + Path(item['image']).suffix.lower())
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(base / item['image'], target)
        label_path = destination / 'labels' / split / f'{stem}.txt'
        label_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.write_text(''.join(' '.join(map(str, row)) + '\n' for row in item['labels']), encoding='utf8')
        files.extend([{'path': relative.as_posix(), 'sha256': file_sha256(target)},
                      {'path': label_path.relative_to(destination).as_posix(), 'sha256': file_sha256(label_path)}])
        item['prepared_image'] = relative.as_posix()
        for row in item['labels']:
            area = row[3] * item['width'] * row[4] * item['height']
            size = 'small' if area < 32 ** 2 else 'medium' if area < 96 ** 2 else 'large'
            distribution[(split, classes[row[0]], size)] += 1
        coverage.update(item.get('coverage_tags', []))
        if index < 48:
            image = cv2.imread(str(target))
            for category, center_x, center_y, box_width, box_height in item['labels']:
                left, right = [round(value * item['width']) for value in (center_x - box_width / 2, center_x + box_width / 2)]
                top, bottom = [round(value * item['height']) for value in (center_y - box_height / 2, center_y + box_height / 2)]
                cv2.rectangle(image, (left, top), (right, bottom), (0, 190, 255), 2)
                cv2.putText(image, classes[category], (left, max(top, 15)), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 190, 255), 1)
            preview = destination / 'previews' / f'{stem}.jpg'
            preview.parent.mkdir(exist_ok=True)
            cv2.imwrite(str(preview), cv2.resize(image, (640, max(1, round(640 * item['height'] / item['width'])))))
            preview_cards.append(f'<figure><img width="640" src="previews/{stem}.jpg"><figcaption>{html.escape(item["id"])} · {split}</figcaption></figure>')
    class_support = {split: {row[0] for item in records if item['split'] == split for row in item['labels']} for split in ('train', 'val')}
    manifest = {'schema_version': 2, 'input_manifest_sha256': file_sha256(manifest_path), 'seed': seed,
        'classes': list(classes), 'split_images': counts, 'files': files, 'records': records,
        'independent_test_available': bool(counts.get('test')), 'training_ready': all(values == set(range(len(classes))) for values in class_support.values()),
        'source_group_count': len(grouped), 'coverage': dict(coverage)}
    write_json(destination / 'dataset_manifest.json', manifest)
    write_json(destination / 'dataset.yaml', {'path': '.', 'train': 'images/train', 'val': 'images/val',
        **({'test': 'images/test'} if counts.get('test') else {}), 'names': list(classes)})
    write_json(destination / 'annotation_report.json', {'accepted': len(records), 'quarantined': rejected,
        'coverage': dict(coverage), 'coverage_unknown_images': sum(not item.get('coverage_tags') for item in records)})
    write_json(destination / 'duplicate_report.json', {'exact_removed': exact, 'near_pairs': near,
        'policy': 'Near duplicates are grouped, not automatically deleted; unrelated images can hash similarly.'})
    write_json(destination / 'source_license_manifest.json', spec['sources'])
    with (destination / 'class_distribution.csv').open('w', newline='', encoding='utf8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['split', 'class', 'source_pixel_area_bin', 'instances'])
        writer.writerows([*key, value] for key, value in sorted(distribution.items()))
    (destination / 'dataset_preview.html').write_text('<!doctype html><meta charset="utf-8"><title>ForkSight AI dataset review</title><h1>Reviewed corpus</h1>' + ''.join(preview_cards), encoding='utf8')
    (destination / 'split_integrity_report.md').write_text(f'# Split integrity\n\nSeed: {seed}. Components: {len(grouped)}. Split images: {counts}.\n\nAll supplied group keys and perceptual neighbors stay together. Group metadata requires human verification; hashes cannot establish independent provenance. Independent test available: {bool(counts.get("test"))}. No adjacent-frame random split.\n', encoding='utf8')
    return manifest


def verify(dataset):
    """Fail before training if any exported bytes, split identity or class contract changed."""
    dataset = Path(dataset).resolve()
    manifest = json.loads((dataset / 'dataset_manifest.json').read_text(encoding='utf8'))
    classes = manifest['classes']
    if (not classes or 'person' not in classes or len(set(classes)) != len(classes)
            or any(label not in ('person',) + ASSET_CLASSES for label in classes) or not manifest['training_ready']):
        raise ValueError('A reviewed supported-class train/validation corpus is required.')
    for item in manifest['files']:
        path = (dataset / item['path']).resolve()
        if not path.is_relative_to(dataset) or file_sha256(path) != item['sha256']:
            raise ValueError('Dataset file integrity mismatch.')
    groups = {}
    for record in manifest['records']:
        for key in record['group_keys'] + ['pixels:' + record['pixel_sha256']]:
            if key in groups and groups[key] != record['split']:
                raise ValueError('Source group leakage.')
            groups[key] = record['split']
    return manifest
