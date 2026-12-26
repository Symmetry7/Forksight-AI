"""CUDA-only V2 experiments with reviewed dataset integrity, resumable checkpoints and measured exports."""

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

from factoryshield.artifacts import file_sha256
from factoryshield.baseline_training import plot_loss_curves, read_loss_history
from factoryshield.evaluation import summarize_accuracy
from factoryshield.local_runtime import disable_external_logging
from factoryshield.research_dataset import verify, write_json


def recipe(smoke=False, seed=42, batch=8, image_size=640):
    """Define a controlled 640px baseline; augmentation applies only to the training loader."""
    if type(batch) is not int or batch < 1 or type(seed) is not int or seed < 0 or image_size not in (640, 960, 1280):
        raise ValueError('Use a positive integer batch size and a nonnegative seed.')
    return {'epochs': 2 if smoke else 100, 'patience': 25, 'imgsz': image_size, 'batch': batch,
        'seed': seed, 'optimizer': 'AdamW', 'lr0': .001, 'lrf': .01, 'weight_decay': .0005,
        'deterministic': True, 'amp': False, 'workers': 2, 'cache': False,
        'save': True, 'save_period': 1 if smoke else 5, 'val': True, 'plots': True,
        'hsv_h': .01, 'hsv_s': .3, 'hsv_v': .2, 'degrees': 0, 'translate': .05,
        'scale': .25, 'shear': 0, 'perspective': .0001, 'flipud': 0, 'fliplr': .5,
        'mosaic': .2, 'close_mosaic': 10, 'mixup': 0, 'copy_paste': 0,
        'device': 0, 'exist_ok': False}


def run(dataset, weights, output, *, execute=False, smoke=False, seed=42, batch=8, resume=None,
        image_size=640, architecture='yolo'):
    """Plan without side effects; execute only on CUDA with a hash-verified reviewed corpus and local weights."""
    if architecture not in ('yolo', 'rtdetr'):
        raise ValueError('Use the yolo or rtdetr detector family with trusted local transfer weights.')
    dataset, weights, output = Path(dataset).resolve(), Path(weights).resolve(), Path(output).resolve()
    manifest = verify(dataset)
    if not weights.is_file():
        raise FileNotFoundError('Supply trusted local V1/yolo11n/yolo11s weights; no implicit downloads.')
    import torch
    plan = {'training_started': False, 'dataset_version': file_sha256(dataset / 'dataset_manifest.json'),
        'weights_sha256': file_sha256(weights), 'parameters': recipe(smoke, seed, batch, image_size),
        'model_family': architecture, 'classes': manifest['classes'],
        'smoke_only': smoke, 'independent_test_available': manifest['independent_test_available'],
        'python': platform.python_version(), 'versions': {name: version(name) for name in ('torch', 'ultralytics', 'numpy')},
        'cuda_available': torch.cuda.is_available(), 'cuda_version': torch.version.cuda,
        'cuda_device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        'gpu_memory_bytes': torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None}
    if not execute:
        return plan
    if not torch.cuda.is_available():
        raise RuntimeError('CPU training is disabled. Select a Colab CUDA runtime.')
    subprocess.run([sys.executable, '-m', 'pip', 'check'], check=True)
    if version('ultralytics') != '8.4.250':
        raise RuntimeError('Use the reviewed Ultralytics 8.4.250 API; verify a new version separately.')
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    disable_external_logging()
    from ultralytics import YOLO, RTDETR
    model_class = YOLO if architecture == 'yolo' else RTDETR
    if resume:
        prior = json.loads((output / 'experiment.json').read_text(encoding='utf8'))
        if any(prior[key] != plan[key] for key in ('dataset_version', 'weights_sha256', 'parameters', 'versions', 'model_family', 'classes')):
            raise ValueError('Resume dataset, initialization, recipe and runtime must match the interrupted experiment.')
        checkpoint = Path(resume).resolve()
        if checkpoint != output / 'run/weights/last.pt' or not checkpoint.is_file():
            raise ValueError('Resume only this experiment’s last.pt.')
        model = model_class(str(checkpoint))
    else:
        output.mkdir(parents=True, exist_ok=False)
        model = model_class(str(weights))
    if model.task != 'detect':
        raise ValueError('Only object-detection checkpoints are supported.')
    plan['architecture'] = str(model.model.yaml.get('scale', 'unknown'))
    plan['training_started'] = True
    write_json(output / 'experiment.json', plan)
    data = {'path': str(dataset), 'train': 'images/train', 'val': 'images/val', 'names': manifest['classes']}
    write_json(output / 'data.yaml', data)
    if resume:
        model.train(resume=True)
    else:
        model.train(data=str(output / 'data.yaml'), project=str(output), name='run', **plan['parameters'])
    best = output / 'run/weights/best.pt'
    if not best.is_file():
        raise RuntimeError('Training did not produce best.pt.')
    trained = model_class(str(best))
    if [trained.names[index].lower() for index in range(len(trained.names))] != manifest['classes']:
        raise ValueError('Trained class mapping does not match the dataset.')
    metrics = trained.val(data=str(output / 'data.yaml'), split='val', imgsz=image_size, batch=1, device=0,
        conf=.001, iou=.7, max_det=300, augment=False, rect=False, plots=True,
        project=str(output), name='validation', exist_ok=False)
    report = {'status': 'smoke_completed' if smoke else 'training_completed', 'weights_sha256': file_sha256(best),
        'validation': summarize_accuracy(metrics), 'speed': metrics.speed, 'test_results': None,
        'warning': 'Validation-selected checkpoint; no independent real CCTV performance claim.'}
    plot_loss_curves(read_loss_history(output / 'run/results.csv'), output / 'loss_curves.png')
    write_json(output / 'results.json', report)
    shutil.make_archive(str(output) + '-results', 'zip', output)
    return report


def main():
    """Require explicit execution; defaults only inspect prerequisites and emit a plan."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('dataset', 'weights', 'output'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--resume')
    parser.add_argument('--image-size', type=int, choices=(640, 960, 1280), default=640)
    parser.add_argument('--architecture', choices=('yolo', 'rtdetr'), default='yolo')
    args = parser.parse_args()
    print(json.dumps(run(**vars(args)), indent=2))


if __name__ == '__main__':
    main()
