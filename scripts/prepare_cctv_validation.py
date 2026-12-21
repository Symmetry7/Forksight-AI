"""Create bounded upload fixtures from existing local footage; never download footage or claim it is real CCTV."""

import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def main():
    """Encode a short publisher-synthetic clip, an exact reference-plane fixture and a corrupt upload fixture."""
    output = ROOT / 'outputs/cctv-validation'
    output.mkdir(exist_ok=True)
    source = ROOT / 'data/public_tracking/nvidia_warehouse020/Camera_0000.mp4'
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError('Existing local warehouse footage is required; no download is attempted.')
    fps = capture.get(cv2.CAP_PROP_FPS)
    width, height = round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    target = output / 'publisher-synthetic-warehouse.mp4'
    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError('MP4 fixture encoder is unavailable.')
    try:
        for number in range(96):
            success, frame = capture.read()
            if not success:
                raise RuntimeError(f'Could not decode source frame {number}')
            writer.write(frame)
    finally:
        capture.release()
        writer.release()
    reference = output / 'controlled-floor-reference.avi'
    writer = cv2.VideoWriter(str(reference), cv2.VideoWriter_fourcc(*'MJPG'), 10, (640, 360))
    for number in range(30):
        frame = np.full((360, 640, 3), 70, np.uint8)
        for horizontal in range(40, 601, 56):
            cv2.line(frame, (horizontal, 40), (horizontal, 320), (105, 105, 105), 1)
        for vertical in range(40, 321, 56):
            cv2.line(frame, (40, vertical), (600, vertical), (105, 105, 105), 1)
        cv2.rectangle(frame, (40, 40), (600, 320), (220, 220, 220), 2)
        cv2.putText(frame, 'CONTROLLED REFERENCE PLANE: 10m x 5m', (45, 24), cv2.FONT_HERSHEY_SIMPLEX, .52, (220, 220, 220), 1)
        writer.write(frame)
    writer.release()
    (output / 'corrupt.mp4').write_bytes(b'FactoryShield deliberately corrupted video fixture\x00\x01')
    manifest = {'warehouse': {'path': str(target), 'source': str(source), 'source_frame_range_zero_based': [0, 95],
        'provenance': 'NVIDIA publisher-generated synthetic warehouse; NOT independently recorded real-world CCTV',
        'fps': fps, 'resolution': [width, height], 'frames': 96},
        'reference_plane': {'path': str(reference), 'pixel_points': [[40, 40], [600, 40], [600, 320], [40, 320]],
                            'floor_points_m': [[0, 5], [10, 5], [10, 0], [0, 0]], 'provenance': 'Authored exact test plane; not an industrial scene'},
        'corrupt': 'Explicit rejection fixture, not a real damaged camera recording'}
    (output / 'fixture-manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf8')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
