"""Independent per-frame object detection; no object identities or tracking."""

from dataclasses import dataclass
import math
from pathlib import Path
from time import perf_counter
from typing import Protocol, runtime_checkable

import cv2
import numpy as np


DEFAULT_MODEL = "yolo11n.pt"
MODEL_PRESETS = {"yolo11n": "yolo11n.pt", "yolo11s": "yolo11s.pt"}
TARGET_LABELS = {"person": "pedestrian", "pedestrian": "pedestrian", "worker": "pedestrian",
                 "forklift": "forklift"}


@dataclass(frozen=True)
class Detection:
    """One label, confidence, and (left, top, right, bottom) pixel box."""

    label: str
    confidence: float
    box: tuple[int, int, int, int]


@dataclass(frozen=True)
class DetectionResult:
    """All detections from one frame and its synchronous prediction latency."""

    detections: tuple[Detection, ...]
    inference_ms: float


@runtime_checkable
class Detector(Protocol):
    """Contract for interchangeable backends returning the same per-frame result."""

    supported_classes: tuple[str, ...]
    device: str

    def detect(self, frame: np.ndarray) -> DetectionResult:
        """Return target detections and synchronous prediction latency for one BGR frame."""
        ...


def resolve_model(model_path: str) -> str:
    """Expand a built-in model alias while leaving explicit custom paths unchanged."""
    return MODEL_PRESETS.get(model_path, model_path)


def resolve_device(device: str) -> str:
    """Validate CPU or a single CUDA index and fail instead of silently falling back."""
    if device == "cpu":
        return device
    index_text = "0" if device == "cuda" else device.removeprefix("cuda:")
    if not index_text.isdecimal():
        raise ValueError("Device must be cpu, cuda, cuda:N, or a nonnegative GPU index.")
    import torch

    index = int(index_text)
    if not torch.cuda.is_available() or index >= torch.cuda.device_count():
        raise RuntimeError(f"CUDA device {index} is unavailable in this PyTorch installation.")
    return f"cuda:{index}"


def create_detector(model_path: str = DEFAULT_MODEL, confidence: float = 0.5,
                    device: str = "cpu", image_size: int = 640) -> Detector:
    """Build the YOLO backend behind the shared interface; callers only use Detector."""
    return YOLODetector(model_path, confidence, device, image_size)


def load_model(model_path: str):
    """Import YOLO only when detection is requested and load its weights once."""
    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise RuntimeError(
            "Detection requires Ultralytics. Install requirements.txt in your environment."
        ) from error
    return YOLO(model_path)


class YOLODetector:
    """Filter a YOLO detection model to explicitly named pedestrian/forklift classes."""

    def __init__(self, model_path: str = DEFAULT_MODEL,
                 confidence: float = 0.5, device: str = "cpu", image_size: int = 640) -> None:
        """Validate settings, load weights, and discover supported target classes."""
        if not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("Detection confidence must be between 0 and 1.")
        if image_size <= 0 or image_size % 32:
            raise ValueError("Image size must be a positive multiple of 32.")
        model_path = resolve_model(model_path)
        if model_path not in MODEL_PRESETS.values() and not Path(model_path).is_file():
            raise FileNotFoundError(f"Model file does not exist: {model_path}")
        self.confidence = confidence
        self.device = resolve_device(device)
        self.image_size = image_size
        self.model_path = model_path
        try:
            self._model = load_model(model_path)
            if self._model.task != "detect":
                raise ValueError("Use an object detection model, not segmentation or pose weights.")
            names = self._model.names
            entries = names.items() if isinstance(names, dict) else enumerate(names)
            self._labels = {
                int(class_id): TARGET_LABELS[name.strip().casefold()]
                for class_id, name in entries if name.strip().casefold() in TARGET_LABELS
            }
        except Exception as error:
            raise RuntimeError(f"Could not load detection model '{model_path}': {error}") from error
        if not self._labels:
            raise ValueError("Model has no person, pedestrian, worker, or forklift class.")
        self.supported_classes = tuple(sorted(set(self._labels.values())))

    def _synchronize(self) -> None:
        """Wait for CUDA work so timing is valid even when a frame has no boxes."""
        if self.device != "cpu":
            import torch

            torch.cuda.synchronize(self.device)

    def detect(self, frame: np.ndarray) -> DetectionResult:
        """Predict one BGR frame and return zero or more clipped target boxes."""
        if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
                or frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0):
            raise ValueError("Detection requires a nonempty uint8 BGR image with 3 channels.")
        try:
            self._synchronize()
            started = perf_counter()
            predictions = self._model.predict(
                source=frame, conf=self.confidence, classes=list(self._labels),
                device=self.device, imgsz=self.image_size, quantize="fp32",
                iou=0.7, max_det=300, augment=False, verbose=False, save=False,
            )
            rows = predictions[0].boxes.data.cpu().numpy()
            self._synchronize()
        except Exception as error:
            raise RuntimeError(f"Object inference failed: {error}") from error
        inference_ms = (perf_counter() - started) * 1000
        height, width = frame.shape[:2]
        detections = []
        for row in rows:
            if len(row) != 6 or not np.isfinite(row).all():
                continue
            left, top, right, bottom, score, class_id = row
            label = self._labels.get(int(class_id)) if class_id == int(class_id) else None
            if label is None or not self.confidence <= score <= 1:
                continue
            left = int(np.clip(left, 0, width - 1))
            right = int(np.clip(right, 0, width - 1))
            top = int(np.clip(top, 0, height - 1))
            bottom = int(np.clip(bottom, 0, height - 1))
            if right <= left or bottom <= top:
                continue
            detections.append(Detection(label, float(score), (left, top, right, bottom)))
        return DetectionResult(tuple(detections), inference_ms)


ObjectDetector = YOLODetector


def draw_detections(frame: np.ndarray, detections: tuple[Detection, ...]) -> np.ndarray:
    """Draw boxes, class names, and confidence scores on a copy of the frame."""
    display = frame.copy()
    for detection in detections:
        left, top, right, bottom = detection.box
        color = (0, 220, 0) if detection.label == "pedestrian" else (0, 180, 255)
        cv2.rectangle(display, (left, top), (right, bottom), color, 2)
        label = f"{detection.label} {detection.confidence:.2f}"
        position = (left, max(18, top - 8))
        cv2.putText(display, label, position, cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(display, label, position, cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, color, 1, cv2.LINE_AA)
    return display
