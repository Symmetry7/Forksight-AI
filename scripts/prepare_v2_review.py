"""Build private, temporally spaced failure galleries and CVAT tasks for existing real development clips."""

import argparse
import html
import json
from pathlib import Path

import cv2

from factoryshield.artifacts import file_sha256
from factoryshield.dashboard_pipeline import prepare_offline_runtime
from factoryshield.detection import draw_detections
from factoryshield.research_annotations import export_cvat
from factoryshield.research_dataset import write_json
from factoryshield.tracking import TrackerConfig, create_tracker
from factoryshield.tracking_evaluation import frame_detections
from dataclasses import asdict


ROOT = Path(__file__).resolve().parents[1]


def main():
    """Mine development-only cached predictions; emit no verified labels and never read held-out sources."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    prepare_offline_runtime(ROOT)
    cards, tasks = [], []
    sources = ROOT / 'outputs/supplied-cctv-2026-12-22'
    for video in sorted((sources / 'sources/real/videos').glob('*.mp4')):
        cache = sources / f'cache/videos-{video.stem}-640.json'
        sequence = json.loads(cache.read_text(encoding='utf8'))
        if sequence['source_video_sha256'] != file_sha256(video):
            raise ValueError('Cached detections no longer match source video.')
        tracker = create_tracker('bytetrack', TrackerConfig(high_confidence=.25, new_track_confidence=.3))
        task_dir = args.output / video.stem
        task_dir.mkdir()
        for frame in sequence['frames']:
            result = tracker.update(frame_detections(frame), frame['frame'], frame['timestamp_s'])
            frame['tracks'] = [asdict(item) for item in result.tracks]
        tracker.reset()
        export_cvat(sequence, task_dir / 'unverified-predictions.xml')
        task = {'video': str(video), 'source_sha256': file_sha256(video), 'cache_sha256': file_sha256(cache),
            'name': video.stem, 'width': sequence['width'], 'height': sequence['height'],
            'frame_count': len(sequence['frames']), 'timestamps_s': [row['timestamp_s'] for row in sequence['frames']],
            'role': 'development', 'group': 'mendeley-facility-1',
            'related_sequence': '0_te10-0_te11' if video.stem in {'0_te10', '0_te11'} else video.stem,
            'priority': 1 if video.stem in {'0_te10', '0_te11'} else 2,
            'annotation_status': 'unverified', 'ground_truth_available': False,
            'required_review': 'Correct all boxes/IDs, missing persons/forklifts, outside/occluded states and worker roles on every frame.'}
        write_json(task_dir / 'task.json', task)
        write_json(task_dir / 'review-template.json', {'task_sha256': file_sha256(task_dir / 'task.json'),
            'annotation_sha256': 'FILL_AFTER_EDITING_CVAT_EXPORT', 'frames': {str(number): {'verified': False,
                'reviewer': '', 'exhaustive_classes': []} for number in range(task['frame_count'])}})
        tasks.append(task)
        capture = cv2.VideoCapture(str(video))
        selected = {0, task['frame_count'] // 2, task['frame_count'] - 1}
        for index, frame in enumerate(sequence['frames']):
            success, image = capture.read()
            if not success:
                raise ValueError('Decode failed while building review gallery.')
            if index not in selected:
                continue
            annotated = draw_detections(image, frame_detections(frame))
            filename = f'{index:06d}.jpg'
            cv2.imwrite(str(task_dir / filename), annotated)
            write_json(task_dir / f'{index:06d}.json', {'status': 'unverified review candidate', **frame})
            candidates = [item['confidence'] for item in frame['detections'] if item['label'] == 'forklift']
            description = f'{video.stem} · frame {index + 1} · forklift candidates {candidates} · confirm misses/false positives manually'
            cards.append(f'<figure><a href="{video.stem}/{index:06d}.json"><img width="640" src="{video.stem}/{filename}"></a><figcaption>{html.escape(description)}</figcaption></figure>')
        capture.release()
    write_json(args.output / 'tasks.json', tasks)
    (args.output / 'index.html').write_text('<!doctype html><meta charset="utf-8"><title>ForkSight AI development review</title><h1>Unverified development review candidates</h1><p>Model boxes are not ground truth. Click a frame for scores and tracking state. Correct full continuous clips in CVAT before scoring real tracking.</p>' + ''.join(cards), encoding='utf8')
    print(f'Prepared {len(tasks)} unverified video tasks and {len(cards)} spaced preview frames.')


if __name__ == '__main__':
    main()
