"""Capture public upstream metadata and selected source text for review without executing downloaded code."""

import argparse
import hashlib
import json
from pathlib import Path
import urllib.error
import urllib.request


REFERENCES = {
    'yihong1120/Construction-Hazard-Detection': ['src/main.py', 'main.py', 'src/detection/detector.py'],
    'Jatinh0409/Construction-Site-Safety-Monitoring-System-using-Computer-Vision': ['main.py', 'multi_camera.py', 'batch_process.py'],
    'roboflow/supervision': ['src/supervision/detection/zones/polygon_zone.py', 'src/supervision/detection/zones/_track_ids.py'],
    'nisha572/ai-construction-safety-detection': ['pipeline.py', 'vision/rules.py', 'benchmark_tracking.py'],
    'ifzhang/ByteTrack': ['yolox/tracker/byte_tracker.py'],
    'NirAharon/BoT-SORT': ['tracker/bot_sort.py', 'tracker/gmc.py'],
    'tum-fml/loco': ['README.md', 'LICENSE'],
    'noahcao/OC_SORT': ['trackers/ocsort_tracker/ocsort.py'],
    'tryolabs/norfair': ['norfair/tracker.py'],
}


def fetch(url):
    request = urllib.request.Request(url, headers={'User-Agent': 'ForkSight-AI-research-audit'})
    with urllib.request.urlopen(request, timeout=30) as response:
        content = response.read(3 * 1024 * 1024 + 1)
    if len(content) > 3 * 1024 * 1024:
        raise ValueError('Source file exceeds review budget.')
    return content


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    for repository, paths in REFERENCES.items():
        record = {'repository': repository, 'url': f'https://github.com/{repository}', 'source_files': []}
        try:
            metadata = json.loads(fetch(f'https://api.github.com/repos/{repository}'))
            branch = metadata['default_branch']
            commit = json.loads(fetch(f'https://api.github.com/repos/{repository}/commits/{branch}'))['sha']
            record.update(commit=commit, license=(metadata.get('license') or {}).get('spdx_id'),
                          stars=metadata['stargazers_count'], updated=metadata['pushed_at'])
            for source in paths:
                url = f'https://raw.githubusercontent.com/{repository}/{commit}/{source}'
                try:
                    content = fetch(url)
                    destination = args.output / repository.replace('/', '__') / source
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_bytes(content)
                    record['source_files'].append({'path': source, 'url': url,
                        'sha256': hashlib.sha256(content).hexdigest(), 'bytes': len(content)})
                except (urllib.error.URLError, ValueError) as error:
                    record['source_files'].append({'path': source, 'error': str(error)})
        except (urllib.error.URLError, ValueError, KeyError) as error:
            record['error'] = str(error)
        results.append(record)
        print(json.dumps(record), flush=True)
    (args.output / 'manifest.json').write_text(json.dumps(results, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
