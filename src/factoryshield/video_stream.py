"""Capture frames and describe a webcam or local video file."""

import math
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np


class VideoStream:
    """Own one capture; use a context manager to release it reliably."""

    def __init__(self, source: int | str | Path = 0) -> None:
        """Open a camera index or existing file and read available metadata."""
        self.is_camera = isinstance(source, int)
        if self.is_camera:
            if source < 0:
                raise ValueError("Camera index must be zero or greater.")
            capture_source = source
        else:
            path = Path(source).expanduser()
            if not path.is_file():
                raise FileNotFoundError(f"Video file does not exist: {path}")
            capture_source = str(path.resolve())

        self.source = source
        self.frame_number = 0
        self.processing_fps = 0.0
        self._first_frame_time = None
        self._ended = False
        self._capture = cv2.VideoCapture(capture_source)
        try:
            if not self._capture.isOpened():
                kind = "camera" if self.is_camera else "video file"
                raise RuntimeError(f"Could not open {kind}: {source}")
            self.width = self._positive_property(cv2.CAP_PROP_FRAME_WIDTH)
            self.height = self._positive_property(cv2.CAP_PROP_FRAME_HEIGHT)
            self.source_fps = self._positive_property(cv2.CAP_PROP_FPS)
            count = self._positive_property(cv2.CAP_PROP_FRAME_COUNT)
            self.frame_count = int(count) if count and not self.is_camera else None
        except Exception:
            self.release()
            raise

    def _positive_property(self, property_id: int) -> float | None:
        """Return positive finite metadata, or None when a backend cannot supply it."""
        value = self._capture.get(property_id)
        return value if math.isfinite(value) and value > 0 else None

    def read(self) -> np.ndarray | None:
        """Read a frame, update throughput, and return None at normal file end."""
        if not self._capture.isOpened():
            raise RuntimeError("Video stream is closed.")
        if self._ended:
            return None
        success, frame = self._capture.read()
        if not success or frame is None or frame.size == 0:
            if self.is_camera:
                raise RuntimeError(f"Camera {self.source} stopped delivering frames.")
            if self.frame_number == 0:
                raise RuntimeError(f"Video contains no readable frames: {self.source}")
            if self.frame_count is not None and self.frame_number < self.frame_count:
                raise RuntimeError(
                    f"Video stopped early after {self.frame_number} of "
                    f"{self.frame_count} reported frames."
                )
            self._ended = True
            return None

        self.frame_number += 1
        self.height, self.width = frame.shape[:2]
        now = perf_counter()
        if self._first_frame_time is None:
            self._first_frame_time = now
        else:
            elapsed = now - self._first_frame_time
            if elapsed > 0:
                self.processing_fps = (self.frame_number - 1) / elapsed
        return frame

    def release(self) -> None:
        """Close the capture; calling this more than once is safe."""
        self._capture.release()

    def __enter__(self) -> "VideoStream":
        """Return the opened stream when entering a with block."""
        return self

    def __exit__(self, exception_type, exception, traceback) -> None:
        """Release the capture on normal exit, errors, and keyboard interrupts."""
        self.release()
