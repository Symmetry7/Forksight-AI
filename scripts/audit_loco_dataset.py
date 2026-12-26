"""Acquire pinned publisher COCO annotations and inventory the preserved LOCO image archive."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import urllib.request

from factoryshield.artifacts import file_sha256
from factoryshield.research_dataset import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--commit', required=True)
    args = parser.parse_args()
    if len(args.commit) != 40 or any(character not in '0123456789abcdef' for character in args.commit):
        raise ValueError('Use the verified 40-character publisher commit.')
    destination = args.dataset / 'publisher-annotations.json'
    url = f'https://raw.githubusercontent.com/tum-fml/loco/{args.commit}/rgb/loco-all-v1.json'
    if not destination.exists():
        received = 0
        with urllib.request.urlopen(url, timeout=90) as response, destination.open('xb') as output:
            while chunk := response.read(1024 ** 2):
                received += len(chunk)
                if received > 120 * 1024 ** 2:
                    raise ValueError('Annotation download exceeds the 120 MiB budget.')
                output.write(chunk)
    annotations = json.loads(destination.read_text(encoding='utf8'))
    images = list((args.dataset / 'raw/dataset').rglob('*.jpg'))
    categories = {item['id']: item['name'] for item in annotations['categories']}
    names = Counter(path.name for path in images)
    paths = {path.name: str(path.relative_to(args.dataset)) for path in images if names[path.name] == 1}
    index = {image['id']: paths[image['file_name']] for image in annotations['images'] if image['file_name'] in paths}
    missing = [image['file_name'] for image in annotations['images'] if image['id'] not in index]
    image_records = {image['id']: image for image in annotations['images']}
    invalid = []
    for annotation in annotations['annotations']:
        image = image_records.get(annotation['image_id'])
        left, top, width, height = annotation['bbox']
        if (image is None or annotation['category_id'] not in categories or
                not all(math.isfinite(value) for value in (left, top, width, height)) or
                not (0 <= left < left + width <= image['width'] and 0 <= top < top + height <= image['height'])):
            invalid.append(annotation['id'])
    write_json(args.dataset / 'image-index.json', index)
    record = {'source_url': 'https://github.com/tum-fml/loco', 'annotation_url': url, 'license': 'CC0-1.0',
              'annotations_sha256': file_sha256(destination), 'image_count': len(images),
              'annotated_image_count': len(annotations['images']), 'annotation_count': len(annotations['annotations']),
              'classes': categories, 'boxes_by_class': Counter(categories[item['category_id']] for item in annotations['annotations']),
              'subsets': Counter(path.relative_to(args.dataset / 'raw/dataset').parts[0] for path in images),
              'unmatched_annotation_paths': missing[:20], 'unmatched_annotation_count': len(missing),
              'ambiguous_basenames': sum(count > 1 for count in names.values()),
              'images_without_publisher_annotations': len(images) - len(index),
              'invalid_box_count': len(invalid), 'invalid_annotation_ids_sample': invalid[:20],
              'status': 'quarantined_pending_human_completeness_and_capture_review',
              'limitations': 'Publisher labels do not include people. Capture grouping, bounds, omissions and class mapping need review before joint worker/equipment training. No training or accuracy claim.'}
    write_json(args.dataset / 'inventory.json', record)
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()
