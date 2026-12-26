"""Alternate frozen and current archival jobs on identical footage in fresh isolated stores."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil
import subprocess
import sys
import types
from unittest.mock import patch

from factoryshield.artifacts import file_sha256
from factoryshield.cctv_api import AnalysisOptions
from factoryshield.cctv_store import CCTVStore
from factoryshield.dashboard_pipeline import prepare_offline_runtime
from factoryshield import cctv_analysis
from audit_v2_baseline import timed, summarize


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--baseline-ref', default='827627a5a6f2daa8acb3fbf072b9a2fbc1aafaae')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    prepare_offline_runtime(ROOT)
    import torch
    torch.set_num_threads(4)
    baseline_source = subprocess.check_output(['git', 'show', f'{args.baseline_ref}:src/factoryshield/cctv_analysis.py'], cwd=ROOT).decode('utf8')
    baseline = types.ModuleType('factoryshield._benchmark_baseline')
    baseline.__package__ = 'factoryshield'
    sys.modules[baseline.__name__] = baseline
    exec(compile(baseline_source, '<frozen-cctv-analysis>', 'exec'), baseline.__dict__)
    reports = []
    signatures = []
    for index, (name, module) in enumerate((('baseline', baseline), ('current', cctv_analysis), ('current', cctv_analysis), ('baseline', baseline))):
        store = CCTVStore(ROOT, directory=args.output / f'{index}-{name}')
        staged = store.managed('staging/source.mp4')
        staged.parent.mkdir(exist_ok=True)
        shutil.copyfile(args.source, staged)
        video = store.validate_upload(staged, args.source.name, 'benchmark')
        options = AnalysisOptions(video_id=video['id']).model_dump(exclude={'video_id'})
        state = store.create_session(video['id'], options)
        samples = defaultdict(list)
        contexts = []
        for owner, method in ((CCTVStore, 'save_session'), (CCTVStore, 'save_frame'), (CCTVStore, 'check_space'),
                              (module.FrameAnalyzer, 'analyze'), (module.IncidentRecorder, 'record')):
            context = patch.object(owner, method, timed(getattr(owner, method), samples[method]))
            context.start()
            contexts.append(context)
        try:
            jobs = module.CCTVJobs(store)
            jobs._run(state, jobs.stop)
        finally:
            for context in reversed(contexts):
                context.stop()
        final = store.session(state['id'])
        if final['status'] != 'completed' or final['processed_frames'] != video['metadata']['frame_count']:
            raise RuntimeError('Incomplete benchmark run.')
        signatures.append([[(item['id'], item['label'], item['box'], item['confidence'], item['observed']) for item in store.frame(state['id'], number)['objects']]
                           for number in range(1, final['processed_frames'] + 1)])
        reports.append({'pipeline': name, 'frames': final['processed_frames'], 'elapsed_s': final['elapsed_s'],
                        'fps': final['processed_frames'] / final['elapsed_s'],
                        'risk_frames': final['risk_frames'], 'inclusive_stages': {key: summarize(value) for key, value in samples.items()}})
        print(json.dumps(reports[-1]), flush=True)
    report = {'baseline_ref': args.baseline_ref, 'source_sha256': file_sha256(args.source),
              'threads': 4, 'runs': reports, 'identical_tracks': all(value == signatures[0] for value in signatures),
              'scope': 'Full archival job with cold model initialization; excludes upload validation, HTTP and frontend. Baseline job uses current shared detector/store dependencies. Nested stage times overlap. No accuracy ground truth.'}
    (args.output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
