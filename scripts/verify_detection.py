"""Run real inference on temporary synthetic footage, optionally using a local image."""

import argparse
from pathlib import Path
import tempfile

import cv2
import numpy as np

from factoryshield.cli import main as run_cli
from factoryshield.detection import DEFAULT_MODEL, ObjectDetector, draw_detections
from factoryshield.video_stream import VideoStream


def main() -> None:
    """Create six frames, verify real inference/rendering, then exercise the headless CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="YOLO detection weights")
    parser.add_argument("--image", type=Path, help="optional local image to repeat in the video")
    args = parser.parse_args()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    if args.image is not None:
        image = cv2.imread(str(args.image))
        if image is None:
            parser.error(f"Could not read image: {args.image}")
        frame = cv2.resize(image, (640, 480))
    detector = ObjectDetector(args.model)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "synthetic.avi"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"),
                                 10.0, (640, 480))
        try:
            if not writer.isOpened():
                raise RuntimeError("Could not create the synthetic video.")
            for _ in range(6):
                writer.write(frame)
        finally:
            writer.release()
        frames_read = 0
        objects_found = 0
        with VideoStream(path) as stream:
            while (decoded := stream.read()) is not None:
                result = detector.detect(decoded)
                display = draw_detections(decoded, result.detections)
                if display.shape != decoded.shape or not np.isfinite(result.inference_ms):
                    raise RuntimeError("Invalid rendering shape or inference time.")
                frames_read += 1
                objects_found += len(result.detections)
                print(f"Frame {frames_read}: {len(result.detections)} detections, "
                      f"inference {result.inference_ms:.1f} ms")
        if frames_read != 6:
            raise RuntimeError(f"Expected 6 frames, decoded {frames_read}.")
        print(f"Real inference verified: {frames_read} frames, {objects_found} total detections.")
        exit_code = run_cli(["--video", str(path), "--detect", "--model", args.model,
                             "--no-display"])
        if exit_code != 0:
            raise RuntimeError(f"Headless detection CLI failed with exit code {exit_code}.")


if __name__ == "__main__":
    main()
