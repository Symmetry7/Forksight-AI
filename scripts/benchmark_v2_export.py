"""Export a copy of frozen V1 and compare FP32 CPU predictions and latency without training."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np

from factoryshield.artifacts import file_sha256
from factoryshield.dashboard_pipeline import prepare_offline_runtime
from factoryshield.detection import create_detector
from factoryshield.diagnostics import spatial_matches
from factoryshield.research_dataset import write_json


ROOT = Path(__file__).resolve().parents[1]


def main():
    """Measure identical decoded frames at four threads and require class/box/score parity before promotion."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    prepare_offline_runtime(ROOT)
    from ultralytics import YOLO
    import onnxruntime as ort
    original = ROOT / 'models/factoryshield_phase2e_best.pt'
    weights_hash = file_sha256(original)
    copied = args.output / 'frozen-v1.pt'
    shutil.copyfile(original, copied)
    exported = YOLO(str(copied)).export(format='onnx', imgsz=640, dynamic=True, simplify=False,
        opset=17, device='cpu', quantize='fp32', nms=False)
    frames = []
    for name in ('0_te10', '0_te11'):
        video = ROOT / f'outputs/supplied-cctv-2026-12-22/sources/real/videos/{name}.mp4'
        capture = cv2.VideoCapture(str(video))
        number = 0
        while True:
            success, frame = capture.read()
            if not success:
                break
            if number % 6 == 0:
                frames.append((name, number, frame))
            number += 1
        capture.release()
    reports, predictions = {}, {}
    session_options_class = ort.SessionOptions
    def bounded_options():
        """Build explicitly bounded CPU options for all ORT sessions created by the adapter."""
        options = session_options_class()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        return options
    import os
    with patch.dict(os.environ, {'ORT_INTRA_OP_NUM_THREADS': '4'}), patch.object(ort, 'SessionOptions', bounded_options):
        for name, path in [('pytorch', original), ('onnx', Path(exported))]:
            detector = create_detector(str(path), .1, 'cpu', 640)
            for _ in range(3):
                detector.detect(frames[0][2])
            samples, outputs = [], []
            started = perf_counter()
            for clip, number, frame in frames:
                result = detector.detect(frame)
                samples.append(result.inference_ms)
                outputs.append({'clip': clip, 'source_frame': number, 'detections': [asdict(item) for item in result.detections]})
            reports[name] = {'frames': len(frames), 'median_ms': float(np.median(samples)),
                'p95_ms': float(np.percentile(samples, 95)), 'fps': len(frames) / (perf_counter() - started),
                'threads': 4, 'scope': 'warm adapter inference including preprocessing/NMS; excludes decode/archive/API',
                'samples_ms': samples}
            predictions[name] = outputs
            del detector
    differences = []
    for first, second in zip(predictions['pytorch'], predictions['onnx']):
        truth, compared = first['detections'], second['detections']
        matches = spatial_matches(truth, compared)
        max_pixel = max((max(abs(a - b) for a, b in zip(truth[left]['box'], compared[right]['box'])) for left, right in matches), default=0)
        max_score = max((abs(truth[left]['confidence'] - compared[right]['confidence']) for left, right in matches), default=0)
        if len(matches) != len(truth) or len(matches) != len(compared) or max_pixel > 2 or max_score > .001:
            differences.append({'clip': first['clip'], 'source_frame': first['source_frame'],
                'pytorch_count': len(truth), 'onnx_count': len(compared), 'matched': len(matches),
                'max_coordinate_difference_px': max_pixel, 'max_score_difference': max_score})
    write_json(args.output / 'report.json', {'weight_sha256': weights_hash, 'onnx_sha256': file_sha256(Path(exported)),
        'original_unchanged': file_sha256(original) == weights_hash, 'timings': reports,
        'prediction_parity_pass': not differences, 'differences': differences, 'predictions': predictions,
        'accuracy_parity': None, 'limitation': 'Real development clips lack verified GT. Prediction parity is not accuracy validation. No default-backend change.'})
    print(json.dumps({'timings': {key: {field: value for field, value in item.items() if field != 'samples_ms'} for key, item in reports.items()}, 'different_frames': len(differences)}))


if __name__ == '__main__':
    main()
