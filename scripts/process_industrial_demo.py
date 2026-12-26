"""Process every frame of authorized real footage into an isolated, replayable CCTV archive."""

import argparse
import json
from pathlib import Path
import shutil
from time import perf_counter

from factoryshield.artifacts import file_sha256
from factoryshield.cctv_api import AnalysisOptions
from factoryshield.cctv_analysis import CCTVJobs
from factoryshield.cctv_store import CCTVStore


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--image-size', type=int, choices=(640, 960), default=640)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    store = CCTVStore(ROOT, directory=args.output / 'archive', max_storage_bytes=3 * 1024 ** 3)
    results = []
    for index, source in enumerate(args.sources):
        staged = store.managed(f'staging/source-{index}.mp4')
        staged.parent.mkdir(exist_ok=True)
        shutil.copyfile(source, staged)
        started = perf_counter()
        video = store.validate_upload(staged, source.name, f'demo-source-{index}')
        validation_s = perf_counter() - started
        options = AnalysisOptions(video_id=video['id'], image_size=args.image_size).model_dump(exclude={'video_id'})
        state = store.create_session(video['id'], options)
        jobs = CCTVJobs(store)
        jobs._run(state, jobs.stop)
        final = store.session(state['id'])
        if final['status'] != 'completed' or final['processed_frames'] != video['metadata']['frame_count']:
            raise RuntimeError('Demonstration processing did not complete every source frame.')
        record = {'source': str(source.resolve()), 'source_sha256': file_sha256(source),
                  'video': video, 'session': final, 'validation_elapsed_s': validation_s,
                  'scope': 'Every decoded frame; detector, tracker, counts, risk and immutable archive. No ground-truth accuracy claim.'}
        results.append(record)
        (args.output / 'manifest.json').write_text(json.dumps({'root': str(ROOT), 'archive': str(store.directory.resolve()),
            'records': results, 'real_accuracy': None}, indent=2), encoding='utf8')
        print(json.dumps({'source': source.name, 'frames': final['processed_frames'], 'elapsed_s': final['elapsed_s'],
                          'fps': final['throughput_fps'], 'counts': final['latest_counts'], 'risk_frames': final['risk_frames']}), flush=True)


if __name__ == '__main__':
    main()
