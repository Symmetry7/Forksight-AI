"""Time-aware, per-object motion baselines for calibrated synthetic floor positions, not collision assessment."""

from collections import deque
from dataclasses import dataclass
import hashlib
import json
import math

import cv2
import numpy as np

from factoryshield.calibration import FloorCalibration, FloorPosition


METHODS = ("finite_difference", "least_squares")
HORIZONS_S = (0.5, 1.0, 2.0, 3.0)


def calibration_key(calibration: FloorCalibration) -> str:
    """Fingerprint the validated camera, matrices and support so different calibrations cannot share motion history."""
    encoded = json.dumps(calibration.describe(), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class MotionObservation:
    """One measured metric position with capture time and an explicit calibration identity; never a prediction."""

    timestamp_s: float
    position: FloorPosition
    calibration_id: str

    def __post_init__(self) -> None:
        """Reject nonfinite times, nonmetric/uncalibrated positions and missing calibration provenance."""
        if (not math.isfinite(self.timestamp_s) or self.timestamp_s < 0
                or not isinstance(self.position, FloorPosition)
                or not np.isfinite([self.position.x_m, self.position.y_m]).all()
                or self.position.units != "m" or self.position.provenance not in ("synthetic_calibration", "user_measured_unverified")
                or not self.position.camera_id or not isinstance(self.calibration_id, str) or not self.calibration_id):
            raise ValueError("Require finite nonnegative capture seconds and an explicitly calibrated metric position.")


def project_observation(calibration: FloorCalibration, timestamp_s: float, pixel, *, camera_id: str,
                        image_size: tuple[int, int], plane_confirmed: bool = False) -> MotionObservation:
    """Convert a verified floor-contact pixel through Phase 4 before attaching a timestamp and calibration fingerprint."""
    position = calibration.project_ground_contact(pixel, camera_id=camera_id, image_size=image_size,
                                                   plane_confirmed=plane_confirmed)
    return MotionObservation(timestamp_s, position, calibration_key(calibration))


@dataclass(frozen=True)
class MotionConfig:
    """Explicit prototype quality gates and bounded history in seconds, never assumed frame counts."""

    window_s: float = 1.0
    max_points: int = 120
    minimum_dt_s: float = 0.02
    minimum_fit_span_s: float = 0.3
    minimum_fit_points: int = 3
    reset_gap_s: float = 0.75
    max_coast_s: float = 0.5
    stationary_speed_m_s: float = 0.08
    max_speed_m_s: float = 8.0
    max_fit_residual_m: float = 0.2

    def __post_init__(self) -> None:
        """Reject inconsistent temporal/quality gates rather than permitting unbounded or singular fits."""
        positive = (self.window_s, self.minimum_dt_s, self.minimum_fit_span_s, self.reset_gap_s,
                    self.max_coast_s, self.max_speed_m_s, self.max_fit_residual_m)
        if (any(not math.isfinite(value) or value <= 0 for value in positive)
                or not math.isfinite(self.stationary_speed_m_s) or not 0 <= self.stationary_speed_m_s < self.max_speed_m_s
                or type(self.max_points) is not int or type(self.minimum_fit_points) is not int
                or not 3 <= self.minimum_fit_points <= self.max_points
                or not self.minimum_dt_s <= self.minimum_fit_span_s <= self.window_s
                or not self.max_coast_s <= self.reset_gap_s <= self.window_s):
            raise ValueError("Require positive bounded motion settings, minimum 3 LS points and consistent time windows.")


@dataclass(frozen=True)
class MotionEstimate:
    """Velocity quality and its last measured anchor; absent velocity/direction is explicitly None, not fictitious zero."""

    method: str
    calibration_id: str
    query_timestamp_s: float
    observation_timestamp_s: float | None
    observed_position_m: tuple[float, float] | None
    velocity_m_s: tuple[float, float] | None
    raw_velocity_m_s: tuple[float, float] | None
    speed_m_s: float | None
    direction_degrees: float | None
    stationary: bool | None
    reliable: bool
    reasons: tuple[str, ...]
    age_s: float | None
    sample_count: int
    span_s: float
    residual_rmse_m: float | None
    segment_id: int


@dataclass(frozen=True)
class PredictedPosition:
    """One constant-velocity hypothesis, with explicit validity and no claim that it is an observed position."""

    horizon_s: float
    timestamp_s: float
    position_m: tuple[float, float] | None
    reliable: bool
    reasons: tuple[str, ...]


class MotionEstimator:
    """Own one object's measured history in one calibration frame; use separate instances for separate track IDs/classes."""

    def __init__(self, calibration: FloorCalibration, method: str = "least_squares",
                 config: MotionConfig | None = None) -> None:
        """Bind a validated floor frame and chosen method without touching capture or tracker state."""
        if method not in METHODS:
            raise ValueError(f"Unknown motion method: {method}")
        description = calibration.describe()
        self.method = method
        self.config = config or MotionConfig()
        self.calibration_id = calibration_key(calibration)
        self.camera_id = description["camera_id"]
        self._floor_hull = np.asarray(description["floor_support_hull_m"], dtype=np.float32).reshape(-1, 1, 2)
        self._history = deque(maxlen=self.config.max_points)
        self._segment_id = 0

    @property
    def observations(self) -> tuple[MotionObservation, ...]:
        """Expose an immutable snapshot containing measured positions only, never inserted coasted/predicted samples."""
        return tuple(self._history)

    def reset(self) -> None:
        """Discard history on identity discontinuity; a different calibration requires constructing a new estimator."""
        self._history.clear()
        self._segment_id += 1

    def add(self, observation: MotionObservation) -> None:
        """Append one strictly newer compatible measurement, resetting after long occlusion and pruning by elapsed seconds."""
        if (not isinstance(observation, MotionObservation) or observation.calibration_id != self.calibration_id
                or observation.position.camera_id != self.camera_id):
            raise ValueError("Observation uses another camera/calibration; do not combine coordinate frames.")
        point = (observation.position.x_m, observation.position.y_m)
        if cv2.pointPolygonTest(self._floor_hull, point, True) < -1e-6:
            raise ValueError("Measured position is outside calibrated floor support.")
        if self._history:
            elapsed = observation.timestamp_s - self._history[-1].timestamp_s
            if elapsed <= 0:
                raise ValueError("Observation timestamps must strictly increase; duplicates/backward samples are rejected.")
            if elapsed > self.config.reset_gap_s + 1e-9:
                self.reset()
        self._history.append(observation)
        oldest = observation.timestamp_s - self.config.window_s
        while self._history and self._history[0].timestamp_s < oldest - 1e-9:
            self._history.popleft()

    def estimate(self, timestamp_s: float) -> MotionEstimate:
        """Estimate velocity causally using actual time differences; flag coasting and refuse stale/poorly supported fits."""
        if not math.isfinite(timestamp_s) or timestamp_s < 0:
            raise ValueError("Query time must be finite nonnegative seconds.")
        history = self.observations
        latest = history[-1] if history else None
        age = timestamp_s - latest.timestamp_s if latest else None
        if age is not None and age < 0:
            raise ValueError("Cannot query before the latest observation or use future observations.")
        count = len(history)
        span = history[-1].timestamp_s - history[0].timestamp_s if count else 0.0
        velocity, raw, speed, direction, stationary, residual = None, None, None, None, None, None
        reasons = []
        if latest is None:
            reasons.append("no_observations")
        elif age > self.config.max_coast_s + 1e-9:
            reasons.append("stale_observations")
        elif count < (2 if self.method == "finite_difference" else self.config.minimum_fit_points):
            reasons.append("insufficient_history")
        else:
            positions = np.array([[item.position.x_m, item.position.y_m] for item in history])
            times = np.array([item.timestamp_s - latest.timestamp_s for item in history])
            if self.method == "finite_difference":
                elapsed = times[-1] - times[-2]
                if elapsed < self.config.minimum_dt_s - 1e-9:
                    reasons.append("time_baseline_too_short")
                else:
                    raw = tuple(float(value) for value in (positions[-1] - positions[-2]) / elapsed)
            elif span < self.config.minimum_fit_span_s - 1e-9:
                reasons.append("time_baseline_too_short")
            else:
                centered = times - times.mean()
                design = np.column_stack([centered, np.ones(count)])
                coefficients, _, rank, _ = np.linalg.lstsq(design, positions, rcond=None)
                if rank != 2:
                    reasons.append("singular_time_fit")
                else:
                    raw = tuple(float(value) for value in coefficients[0])
                    residual = float(np.sqrt(np.mean(np.sum((design @ coefficients - positions) ** 2, axis=1))))
                    if residual > self.config.max_fit_residual_m:
                        reasons.append("nonlinear_or_noisy_fit")
            if raw is not None and not reasons:
                magnitude = math.hypot(*raw)
                if not math.isfinite(magnitude) or magnitude > self.config.max_speed_m_s:
                    reasons.append("implausible_speed")
                else:
                    stationary = magnitude <= max(self.config.stationary_speed_m_s, 1e-12)
                    velocity = (0.0, 0.0) if stationary else raw
                    speed = math.hypot(*velocity)
                    direction = None if stationary or speed == 0 else math.degrees(math.atan2(velocity[1], velocity[0])) % 360
        if velocity is not None and age > 1e-9:
            reasons.append("occluded_coasting")
        return MotionEstimate(self.method, self.calibration_id, timestamp_s, latest.timestamp_s if latest else None,
                              (latest.position.x_m, latest.position.y_m) if latest else None,
                              velocity, raw, speed, direction, stationary, not reasons, tuple(reasons),
                              age, count, span, residual, self._segment_id)

    def predict(self, estimate: MotionEstimate, horizons_s=HORIZONS_S) -> tuple[PredictedPosition, ...]:
        """Extrapolate from the last measured anchor to query time plus each horizon; never feed forecasts into history."""
        if estimate.calibration_id != self.calibration_id or estimate.method != self.method:
            raise ValueError("Estimate belongs to another calibration or method.")
        if not horizons_s or any(not math.isfinite(horizon) or not 0 < horizon <= 5 for horizon in horizons_s):
            raise ValueError('Prediction horizons must be finite seconds in (0, 5].')
        predictions = []
        for horizon in horizons_s:
            point, reliable, reasons = None, False, estimate.reasons
            if estimate.velocity_m_s is not None:
                elapsed = estimate.age_s + horizon
                point = tuple(estimate.observed_position_m[index] + estimate.velocity_m_s[index] * elapsed
                              for index in (0, 1))
                reliable = estimate.reliable
                if (not np.isfinite(point).all()
                        or cv2.pointPolygonTest(self._floor_hull, point, True) < -1e-6):
                    point, reliable, reasons = None, False, (*reasons, "outside_calibrated_region")
            predictions.append(PredictedPosition(horizon, estimate.query_timestamp_s + horizon,
                                                  point, reliable, reasons))
        return tuple(predictions)
