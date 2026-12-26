"""Class-isolated tracking adapters returning observed pixel positions, never future trajectories."""

from collections import deque
from dataclasses import dataclass
from importlib.metadata import version
import math
from time import perf_counter
from types import SimpleNamespace
from typing import Protocol, runtime_checkable

import cv2
import numpy as np

from factoryshield.detection import Detection, TARGET_LABELS
from factoryshield.industrial import INDUSTRIAL_CLASSES


TRACKER_NAMES = ("bytetrack", "botsort")
TRACKED_CLASSES = INDUSTRIAL_CLASSES


@dataclass(frozen=True)
class TrackerConfig:
    """Shared association thresholds, frame-based lost retention and bounded observation history."""

    high_confidence: float = 0.5
    low_confidence: float = 0.1
    new_track_confidence: float = 0.6
    match_threshold: float = 0.8
    buffer_frames: int = 30
    history_points: int = 90

    def __post_init__(self) -> None:
        """Reject inconsistent confidence bands and unbounded/invalid retention lengths."""
        probabilities = (self.low_confidence, self.high_confidence, self.new_track_confidence, self.match_threshold)
        if (any(not math.isfinite(value) or not 0 <= value <= 1 for value in probabilities)
                or not self.low_confidence < self.high_confidence <= self.new_track_confidence
                or type(self.buffer_frames) is not int or self.buffer_frames < 1
                or type(self.history_points) is not int or self.history_points < 1):
            raise ValueError("Use 0 <= low < high <= new <= 1, match in [0,1], and positive integer buffer/history.")


@dataclass(frozen=True)
class Position:
    """One measured box center in image pixels with sequence-relative seconds and a frame number."""

    frame_number: int
    timestamp_s: float
    center: tuple[float, float]


@dataclass(frozen=True)
class TrackedObject:
    """A confirmed, currently observed object with a session-local stable ID and bounded measured history."""

    track_id: int
    label: str
    confidence: float
    box: tuple[int, int, int, int]
    history: tuple[Position, ...]


@dataclass(frozen=True)
class TrackingResult:
    """Current observations, retained-but-not-visible IDs, expired IDs and complete adapter update latency."""

    tracks: tuple[TrackedObject, ...]
    lost_ids: tuple[int, ...]
    expired_ids: tuple[int, ...]
    tracking_ms: float


@runtime_checkable
class Tracker(Protocol):
    """Interchangeable detection-to-tracks boundary, independent of capture and the detector backend."""

    name: str
    config: TrackerConfig

    def update(self, detections: tuple[Detection, ...], frame_number: int, timestamp_s: float) -> TrackingResult:
        """Associate one consecutive frame, including empty frames, using increasing timestamps."""
        ...

    def reset(self) -> None:
        """Begin a new sequence; IDs and history never imply identity across sessions."""
        ...


class DetectionBatch:
    """Minimal NumPy results container consumed by the installed Ultralytics association API."""

    def __init__(self, rows: np.ndarray) -> None:
        """Store N x 6 xyxy/confidence/class rows, including a correctly shaped empty batch."""
        self.rows = np.asarray(rows, dtype=np.float32).reshape(-1, 6)

    def __len__(self) -> int:
        """Return the detection count required by tracker initialization."""
        return len(self.rows)

    def __getitem__(self, selection) -> "DetectionBatch":
        """Preserve the results interface when the tracker selects high/low-score detections."""
        return DetectionBatch(self.rows[selection])

    @property
    def conf(self) -> np.ndarray:
        """Expose detection confidence without running inference again."""
        return self.rows[:, 4]

    @property
    def cls(self) -> np.ndarray:
        """Expose the class index of each already class-isolated detection."""
        return self.rows[:, 5]

    @property
    def xywh(self) -> np.ndarray:
        """Convert corner boxes to center/size coordinates expected by association."""
        boxes = self.rows[:, :4].copy()
        boxes[:, 2:] -= boxes[:, :2]
        boxes[:, :2] += boxes[:, 2:] / 2
        return boxes


def backend_factory(name: str, config: TrackerConfig):
    """Guard the SimpleNamespace backend args and update row[4]/row[7] identity/index contract below."""
    if version("ultralytics") != "8.4.250" or version("lap") != "0.5.12":
        raise RuntimeError("Tracking requires pinned ultralytics==8.4.250 and lap==0.5.12; install requirements.txt.")
    import lap
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.trackers.bot_sort import BOTSORT

    args = SimpleNamespace(track_high_thresh=config.high_confidence, track_low_thresh=config.low_confidence,
                           new_track_thresh=config.new_track_confidence, match_thresh=config.match_threshold,
                           track_buffer=config.buffer_frames, fuse_score=True, gmc_method="none",
                           proximity_thresh=0.5, appearance_thresh=0.8, with_reid=False, model="auto")
    return (BYTETracker if name == "bytetrack" else BOTSORT)(args)


class UltralyticsTrackerAdapter:
    """Isolate association by semantic class and manage public IDs/history independently of backend IDs."""

    def __init__(self, name: str, config: TrackerConfig | None = None) -> None:
        """Create worker/forklift backends, allocating other supported classes lazily; no ReID weights loaded."""
        if name not in TRACKER_NAMES:
            raise ValueError(f"Unknown tracker: {name}")
        self.name, self.config = name, config or TrackerConfig()
        self._backends = {label: backend_factory(name, self.config) for label in ('pedestrian', 'forklift')}
        self.reset()

    def reset(self) -> None:
        """Clear backend pools and start fresh per-session IDs and bounded history."""
        for backend in self._backends.values():
            backend.reset()
        self._frame_number = 0
        self._timestamp = -1.0
        self._next_id = 1
        self._records = {}

    @property
    def histories(self) -> dict[int, tuple[Position, ...]]:
        """Return an independent snapshot of measured positions for currently retained active/lost tracks."""
        return {record["id"]: tuple(record["history"]) for record in self._records.values()}

    def update(self, detections: tuple[Detection, ...], frame_number: int, timestamp_s: float) -> TrackingResult:
        """Associate detections, retain lost identities briefly and append only observed positions, never extrapolations."""
        started = perf_counter()
        if (type(frame_number) is not int or frame_number != self._frame_number + 1
                or not math.isfinite(timestamp_s) or timestamp_s < 0 or timestamp_s <= self._timestamp):
            raise ValueError("Supply consecutive frames starting at 1 with finite, strictly increasing timestamps >= 0.")
        grouped = {label: [] for label in TRACKED_CLASSES}
        for detection in detections:
            label = TARGET_LABELS.get(detection.label.strip().casefold())
            if (label not in grouped or len(detection.box) != 4
                    or not np.isfinite([*detection.box, detection.confidence]).all()
                    or not 0 <= detection.confidence <= 1
                    or detection.box[2] <= detection.box[0] or detection.box[3] <= detection.box[1]):
                raise ValueError("Tracking accepts finite positive-area supported industrial detections only.")
            grouped[label].append(detection)
        self._frame_number, self._timestamp = frame_number, timestamp_s
        tracks, seen = [], set()
        for label, inputs in grouped.items():
            if inputs and label not in self._backends:
                self._backends[label] = backend_factory(self.name, self.config)
        for label, backend in self._backends.items():
            inputs = grouped[label]
            batch = DetectionBatch(np.asarray([[*detection.box, detection.confidence, 0]
                                               for detection in inputs], dtype=np.float32))
            rows = backend.update(batch)
            for row in rows:
                backend_id, source_index = int(row[4]), int(row[7])
                detection = inputs[source_index]
                key = (label, backend_id)
                record = self._records.get(key)
                if record is None:
                    record = {"id": self._next_id, "history": deque(maxlen=self.config.history_points)}
                    self._next_id += 1
                    self._records[key] = record
                left, top, right, bottom = detection.box
                record["history"].append(Position(frame_number, timestamp_s, ((left + right) / 2, (top + bottom) / 2)))
                record["last_frame"] = frame_number
                seen.add(key)
                tracks.append(TrackedObject(record["id"], label, detection.confidence,
                                            detection.box, tuple(record["history"])))
        lost, expired = [], []
        for key, record in list(self._records.items()):
            if key in seen:
                continue
            if frame_number - record["last_frame"] > self.config.buffer_frames:
                expired.append(record["id"])
                del self._records[key]
            else:
                lost.append(record["id"])
        return TrackingResult(tuple(sorted(tracks, key=lambda track: track.track_id)), tuple(sorted(lost)),
                              tuple(sorted(expired)), (perf_counter() - started) * 1000)


class ByteTrackAdapter(UltralyticsTrackerAdapter):
    """ByteTrack implementation behind FactoryShield's class-aware interface."""

    def __init__(self, config: TrackerConfig | None = None) -> None:
        """Choose ByteTrack while keeping the same thresholds/history semantics as BoT-SORT."""
        super().__init__("bytetrack", config)


class BoTSORTAdapter(UltralyticsTrackerAdapter):
    """BoT-SORT with its XYWH association filter, but deliberately no ReID or camera-motion compensation."""

    def __init__(self, config: TrackerConfig | None = None) -> None:
        """Choose BoT-SORT without downloading appearance weights or estimating transforms."""
        super().__init__("botsort", config)


def create_tracker(name: str = "bytetrack", config: TrackerConfig | None = None) -> Tracker:
    """Select an adapter without changing capture or independent per-frame detection."""
    if name not in TRACKER_NAMES:
        raise ValueError(f"Tracker must be one of {TRACKER_NAMES}.")
    try:
        return (ByteTrackAdapter if name == "bytetrack" else BoTSORTAdapter)(config)
    except ImportError as error:
        raise RuntimeError("Install requirements.txt in the virtual environment before enabling tracking.") from error


def draw_tracks(frame: np.ndarray, tracks: tuple[TrackedObject, ...]) -> np.ndarray:
    """Draw current IDs, confidence and observed-only trails, breaking lines across missed frames."""
    display = frame.copy()
    for track in tracks:
        color = (0, 220, 0) if track.label == "pedestrian" else (0, 180, 255)
        left, top, right, bottom = track.box
        cv2.rectangle(display, (left, top), (right, bottom), color, 2)
        text = f"{track.label} #{track.track_id} {track.confidence:.2f}"
        position = (left, max(18, top - 8))
        cv2.putText(display, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(display, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
        for earlier, later in zip(track.history, track.history[1:]):
            if later.frame_number == earlier.frame_number + 1:
                cv2.line(display, tuple(round(value) for value in earlier.center),
                         tuple(round(value) for value in later.center), color, 2, cv2.LINE_AA)
    return display
