"""Local CVAT video-task interchange with explicit per-frame human verification gates."""

import csv
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

from factoryshield.artifacts import file_sha256
from factoryshield.research_dataset import canonical_box, write_json


def export_cvat(sequence, destination):
    """Export tracker pre-annotations as editable CVAT tracks, never as verified ground truth."""
    root = ET.Element('annotations')
    ET.SubElement(root, 'version').text = '1.1'
    meta = ET.SubElement(root, 'meta')
    task = ET.SubElement(meta, 'task')
    ET.SubElement(task, 'name').text = sequence['name']
    ET.SubElement(task, 'size').text = str(len(sequence['frames']))
    ET.SubElement(task, 'mode').text = 'interpolation'
    size = ET.SubElement(task, 'original_size')
    ET.SubElement(size, 'width').text = str(sequence['width'])
    ET.SubElement(size, 'height').text = str(sequence['height'])
    labels = ET.SubElement(task, 'labels')
    for name in ('person', 'forklift'):
        label = ET.SubElement(labels, 'label')
        ET.SubElement(label, 'name').text = name
        attributes = ET.SubElement(label, 'attributes')
        for key, default, choices in [('role', 'unknown', 'unknown\nwalking_or_standing\nseated_operator'),
                                      ('verified', 'false', 'false\ntrue')]:
            attribute = ET.SubElement(attributes, 'attribute')
            for field, value in [('name', key), ('mutable', 'True'), ('input_type', 'select'),
                                 ('default_value', default), ('values', choices)]:
                ET.SubElement(attribute, field).text = value
    tracks = {}
    for frame in sequence['frames']:
        for prediction in frame.get('tracks', []):
            identifier = prediction['track_id']
            label = 'person' if prediction['label'] == 'pedestrian' else prediction['label']
            if identifier not in tracks:
                tracks[identifier] = ET.SubElement(root, 'track', id=str(identifier), label=label, source='auto')
            box = ET.SubElement(tracks[identifier], 'box', frame=str(frame['frame'] - 1), outside='0',
                occluded='0', keyframe='1', **dict(zip(('xtl', 'ytl', 'xbr', 'ybr'), map(str, prediction['box']))))
            ET.SubElement(box, 'attribute', name='role').text = 'unknown'
            ET.SubElement(box, 'attribute', name='verified').text = 'false'
    ET.indent(root)
    ET.ElementTree(root).write(destination, encoding='utf-8', xml_declaration=True)


def interpolate(first, last, frame):
    """Linearly interpolate CVAT corner boxes; interpolated boxes still require frame-level review."""
    fraction = (frame - int(first.attrib['frame'])) / (int(last.attrib['frame']) - int(first.attrib['frame']))
    return [float(first.attrib[key]) + fraction * (float(last.attrib[key]) - float(first.attrib[key]))
            for key in ('xtl', 'ytl', 'xbr', 'ybr')]


def import_verified(task_path, xml_path, review_path, output):
    """Convert only exhaustively reviewed frames to YOLO/MOT while retaining roles and occlusion flags."""
    task = json.loads(Path(task_path).read_text(encoding='utf8'))
    review = json.loads(Path(review_path).read_text(encoding='utf8'))
    if review.get('task_sha256') != file_sha256(Path(task_path)) or review.get('annotation_sha256') != file_sha256(Path(xml_path)):
        raise ValueError('Review must bind exact task and annotation hashes.')
    reviewed = review.get('frames', {})
    if not reviewed or any(not item.get('reviewer') or item.get('exhaustive_classes') != ['person', 'forklift']
                           or item.get('verified') is not True for item in reviewed.values()):
        raise ValueError('Human reviewer and exhaustive two-class verification required, including empty frames.')
    frame_numbers = sorted(map(int, reviewed))
    if len(set(frame_numbers)) != len(frame_numbers) or any(str(number) not in reviewed or not 0 <= number < task['frame_count'] for number in frame_numbers):
        raise ValueError('Invalid or aliased review frame numbers.')
    root = ET.parse(xml_path).getroot()
    frames = {number: [] for number in frame_numbers}
    identities = set()
    for track in root.findall('track'):
        identifier, label = int(track.attrib['id']) + 1, track.attrib['label']
        if identifier <= 0 or identifier in identities or label not in ('person', 'forklift'):
            raise ValueError('Invalid/reused identity or unrecognized class.')
        identities.add(identifier)
        boxes = sorted(track.findall('box'), key=lambda box: int(box.attrib['frame']))
        indices = [int(box.attrib['frame']) for box in boxes]
        if len(indices) != len(set(indices)) or any(not 0 <= number < task['frame_count'] for number in indices):
            raise ValueError('Invalid track keyframes.')
        for number in frame_numbers:
            preceding = [box for box in boxes if int(box.attrib['frame']) <= number]
            if not preceding:
                continue
            first = preceding[-1]
            if first.attrib.get('outside') == '1':
                continue
            following = [box for box in boxes if int(box.attrib['frame']) > number]
            coordinates = interpolate(first, following[0], number) if following else [float(first.attrib[key]) for key in ('xtl', 'ytl', 'xbr', 'ybr')]
            normalized = canonical_box(label, coordinates, task['width'], task['height'], {'person': 'person', 'forklift': 'forklift'})
            attributes = {item.attrib['name']: item.text for item in first.findall('attribute')}
            role = attributes.get('role', 'unknown')
            if role not in {'unknown', 'walking_or_standing', 'seated_operator'}:
                raise ValueError('Unrecognized worker role.')
            visibility = float(attributes.get('visibility', 0 if first.attrib.get('occluded') == '1' else 1))
            if not math.isfinite(visibility) or not 0 <= visibility <= 1:
                raise ValueError('Visibility must be in [0,1].')
            frames[number].append({'id': identifier, 'label': label, 'box': coordinates, 'yolo': normalized,
                'role': role, 'occluded': first.attrib.get('occluded') == '1', 'visibility': visibility,
                'visibility_basis': 'annotator' if 'visibility' in attributes else 'binary occlusion proxy',
                'interpolated': int(first.attrib['frame']) != number, 'verified': True})
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for number, items in frames.items():
        (output / f'{number:06d}.txt').write_text(''.join(' '.join(map(str, item['yolo'])) + '\n' for item in items), encoding='utf8')
        for item in items:
            left, top, right, bottom = item['box']
            rows.append([number + 1, item['id'], left, top, right - left, bottom - top, 1,
                         1 if item['label'] == 'person' else 2, item['visibility']])
    with (output / 'gt.txt').open('w', newline='', encoding='utf8') as stream:
        csv.writer(stream).writerows(rows)
    continuous = frame_numbers == list(range(task['frame_count']))
    result = {'task': task, 'frames': frames, 'complete_continuous_tracking_gt': continuous,
        'review_sha256': file_sha256(Path(review_path)), 'annotation_sha256': file_sha256(Path(xml_path)),
        'mot_convention': '1-based frame/ID, XYWH, marked=1, class 1 person/2 forklift; use custom two-class evaluation',
        'collision_role_policy': 'Seated operators remain person detections but are not independent pedestrian threats; unknown roles remain unresolved.'}
    write_json(output / 'verified_annotations.json', result)
    return result
