"""Experimental, fail-closed constant-velocity pair risk; no alerts, actuation or safety certification."""

from dataclasses import dataclass
import math

import cv2
import numpy as np

from factoryshield.calibration import FloorCalibration
from factoryshield.motion import MotionEstimate, calibration_key


LEVELS = ("LOW", "CAUTION", "HIGH", "UNKNOWN")


@dataclass(frozen=True)
class RiskConfig:
    """Illustrative circular footprints and quality/proximity thresholds, never validated physical safety limits."""

    horizon_s: float = 3.0
    high_ttc_s: float = 1.5
    caution_clearance_m: float = 0.5
    forklift_radius_m: float = 1.0
    pedestrian_radius_m: float = 0.35
    max_observation_age_s: float = 0.25
    max_position_uncertainty_m: float = 0.5
    max_velocity_uncertainty_m_s: float = 0.75
    max_speed_m_s: float = 8.0

    def __post_init__(self) -> None:
        """Reject negative/nonfinite or inconsistent experimental settings before evaluating any pair."""
        positive = (self.horizon_s, self.high_ttc_s, self.forklift_radius_m, self.pedestrian_radius_m,
                    self.max_observation_age_s, self.max_position_uncertainty_m,
                    self.max_velocity_uncertainty_m_s, self.max_speed_m_s)
        if (any(not math.isfinite(value) or value <= 0 for value in positive)
                or not math.isfinite(self.caution_clearance_m) or self.caution_clearance_m < 0
                or self.high_ttc_s > self.horizon_s):
            raise ValueError("Use finite positive risk settings, nonnegative caution clearance and high TTC <= horizon.")


@dataclass(frozen=True)
class RiskObject:
    """One explicitly classified object and motion estimate; absent uncertainty bounds are unknown, not zero."""

    object_id: str
    label: str
    motion: MotionEstimate | None
    position_uncertainty_m: float | None = None
    velocity_uncertainty_m_s: float | None = None


@dataclass(frozen=True)
class PairRisk:
    """Auditable pair geometry and experimental risk; LOW means no modelled conflict, never a safety guarantee."""

    level: str
    reasons: tuple[str, ...]
    timestamp_s: float
    horizon_s: float
    forklift_id: str | None
    pedestrian_id: str | None
    relative_position_m: tuple[float, float] | None = None
    relative_velocity_m_s: tuple[float, float] | None = None
    current_center_distance_m: float | None = None
    unconstrained_tca_s: float | None = None
    tca_s: float | None = None
    minimum_center_distance_m: float | None = None
    nominal_clearance_m: float | None = None
    uncertainty_minimum_time_s: float | None = None
    uncertainty_adjusted_clearance_m: float | None = None
    ttc_s: float | None = None
    uncertainty_ttc_s: float | None = None
    ttc_status: str = "unavailable"
    uncertainty_radius_now_m: float | None = None
    uncertainty_growth_m_s: float | None = None
    forklift_at_tca_m: tuple[float, float] | None = None
    pedestrian_at_tca_m: tuple[float, float] | None = None
    predicted_conflict_midpoint_m: tuple[float, float] | None = None
    predicted_conflict_timestamp_s: float | None = None


@dataclass(frozen=True)
class SceneRisk:
    """Summary over supplied objects only; missing pairs/unknown objects must not become an empty safe scene."""

    level: str
    reasons: tuple[str, ...]
    pairs: tuple[PairRisk, ...]


def vector_pair(value) -> np.ndarray:
    """Require a finite two-component vector for relative geometry or input validation."""
    array = np.asarray(value, dtype=float)
    if array.shape != (2,) or not np.isfinite(array).all():
        raise ValueError("Expected a finite 2D vector.")
    return array


def closest_approach(relative_position, relative_velocity, horizon_s: float) -> tuple[float | None, float, float]:
    """Return unconstrained TCA, TCA clipped to [0,horizon], and minimum center distance under constant velocity."""
    position, velocity = vector_pair(relative_position), vector_pair(relative_velocity)
    if not math.isfinite(horizon_s) or horizon_s <= 0:
        raise ValueError("Prediction horizon must be positive finite seconds.")
    speed_squared = float(velocity @ velocity)
    unconstrained = -float(position @ velocity) / speed_squared if speed_squared > 1e-18 else None
    bounded = min(horizon_s, max(0.0, unconstrained)) if unconstrained is not None else 0.0
    return unconstrained, bounded, float(np.linalg.norm(position + velocity * bounded))


def first_contact_time(relative_position, relative_velocity, radius_m: float, horizon_s: float,
                       radius_growth_m_s: float = 0.0) -> float | None:
    """Solve ||relative_position + velocity*t|| <= radius + growth*t, including overlap/tangency/linear cases."""
    position, velocity = vector_pair(relative_position), vector_pair(relative_velocity)
    if (not np.isfinite([radius_m, horizon_s, radius_growth_m_s]).all()
            or radius_m <= 0 or horizon_s <= 0 or radius_growth_m_s < 0):
        raise ValueError("Use positive radius/horizon and nonnegative radius growth.")
    displacement, growth = velocity * horizon_s, radius_growth_m_s * horizon_s
    if not np.isfinite(displacement).all() or not math.isfinite(growth):
        raise ValueError("Contact inputs overflow the finite prediction interval.")
    scale = max(float(np.max(np.abs(position))), float(np.max(np.abs(displacement))), radius_m, growth, 1.0)
    position, displacement, radius, growth = position / scale, displacement / scale, radius_m / scale, growth / scale
    quadratic = float(displacement @ displacement) - growth ** 2
    linear = 2 * (float(position @ displacement) - radius * growth)
    constant = float(position @ position) - radius ** 2
    tolerance = 1e-12
    if constant <= tolerance:
        return 0.0
    if abs(quadratic) <= tolerance:
        roots = [-constant / linear] if linear < -tolerance else []
    else:
        discriminant = linear ** 2 - 4 * quadratic * constant
        if discriminant < -tolerance:
            return None
        root_factor = -0.5 * (linear + math.copysign(math.sqrt(max(0, discriminant)), linear))
        roots = ([root_factor / quadratic, constant / root_factor] if abs(root_factor) > tolerance
                 else [-linear / (2 * quadratic)])
    candidates = [min(1.0, max(0.0, root)) * horizon_s for root in roots if -tolerance <= root <= 1 + tolerance]
    return min(candidates) if candidates else None


def minimum_clearance(relative_position, relative_velocity, radius_m: float, growth_m_s: float,
                       horizon_s: float) -> tuple[float, float]:
    """Minimize center distance minus a linearly growing combined radius, not just uncertainty at nominal TCA."""
    position, velocity = vector_pair(relative_position), vector_pair(relative_velocity)
    if not np.isfinite([radius_m, growth_m_s, horizon_s]).all() or radius_m <= 0 or growth_m_s < 0 or horizon_s <= 0:
        raise ValueError("Require finite positive radius/horizon and nonnegative growth.")
    speed = float(np.linalg.norm(velocity))
    if speed <= 1e-9 or growth_m_s >= speed - 1e-12:
        candidate = horizon_s if growth_m_s > 0 else 0.0
    else:
        unbounded = -float(position @ velocity) / speed ** 2
        perpendicular = float(np.linalg.norm(position + velocity * unbounded))
        candidate = unbounded + growth_m_s * perpendicular / (speed * math.sqrt(speed ** 2 - growth_m_s ** 2))
        candidate = min(horizon_s, max(0.0, candidate))
    clearance = float(np.linalg.norm(position + velocity * candidate)) - radius_m - growth_m_s * candidate
    return candidate, clearance


class CollisionRiskEngine:
    """Evaluate supplied forklift/pedestrian pairs in one calibrated floor frame, with explicit UNKNOWN abstention."""

    def __init__(self, calibration: FloorCalibration | None, config: RiskConfig | None = None) -> None:
        """Bind calibration and experimental settings; an uncalibrated engine can only emit UNKNOWN."""
        if config is not None and not isinstance(config, RiskConfig):
            raise ValueError("Expected RiskConfig settings.")
        self.config = config or RiskConfig()
        self.calibration_id = None
        self._hull = None
        if calibration is not None and calibration.is_calibrated:
            self.calibration_id = calibration_key(calibration)
            self._hull = np.asarray(calibration.describe()["floor_support_hull_m"], np.float32).reshape(-1, 1, 2)

    def _state(self, item: RiskObject, timestamp_s: float) -> tuple[dict | None, str | None]:
        """Validate motion quality, timing, units/frame and uncertainty, then align the last measured anchor to now."""
        estimate = item.motion
        if not isinstance(estimate, MotionEstimate) or estimate.reliable is not True or estimate.reasons:
            return None, "missing_or_unreliable_motion"
        if estimate.calibration_id != self.calibration_id:
            return None, "wrong_calibration"
        try:
            position, velocity = vector_pair(estimate.observed_position_m), vector_pair(estimate.velocity_m_s)
            values = [estimate.observation_timestamp_s, estimate.query_timestamp_s, estimate.age_s,
                      estimate.speed_m_s, estimate.span_s]
            if (any(value is None for value in values) or not np.isfinite(values).all()
                    or not 0 <= estimate.observation_timestamp_s <= estimate.query_timestamp_s <= timestamp_s
                    or estimate.sample_count < 2 or estimate.span_s <= 0
                    or abs(estimate.age_s - (estimate.query_timestamp_s - estimate.observation_timestamp_s)) > 1e-6
                    or abs(estimate.speed_m_s - float(np.linalg.norm(velocity))) > 1e-6
                    or estimate.speed_m_s > self.config.max_speed_m_s):
                return None, "invalid_motion_metadata"
            age = timestamp_s - estimate.observation_timestamp_s
            if age > self.config.max_observation_age_s + 1e-9:
                return None, "stale_observations"
            bounds = [item.position_uncertainty_m, item.velocity_uncertainty_m_s]
            if any(value is None for value in bounds) or not np.isfinite(bounds).all() or min(bounds) < 0:
                return None, "missing_or_invalid_uncertainty"
            if (bounds[0] > self.config.max_position_uncertainty_m
                    or bounds[1] > self.config.max_velocity_uncertainty_m_s):
                return None, "uncertainty_exceeds_limit"
            now_position = position + velocity * age
            endpoint = now_position + velocity * self.config.horizon_s
            if any(cv2.pointPolygonTest(self._hull, tuple(point), True) < -1e-6
                   for point in (position, now_position, endpoint)):
                return None, "outside_calibrated_prediction_support"
            return {"position": now_position, "velocity": velocity,
                    "uncertainty_now": bounds[0] + bounds[1] * age, "growth": bounds[1]}, None
        except (ValueError, TypeError, OverflowError):
            return None, "invalid_motion_or_uncertainty"

    def evaluate(self, forklift: RiskObject | None, pedestrian: RiskObject | None, timestamp_s: float) -> PairRisk:
        """Compute nominal/envelope TCA and TTC, abstaining before classification whenever input evidence is inadequate."""
        if not math.isfinite(timestamp_s) or timestamp_s < 0:
            raise ValueError("Risk time must be finite nonnegative seconds.")
        identifiers = tuple(item.object_id if isinstance(item, RiskObject) and isinstance(item.object_id, str)
                            and item.object_id else None for item in (forklift, pedestrian))
        base = dict(timestamp_s=timestamp_s, horizon_s=self.config.horizon_s,
                    forklift_id=identifiers[0], pedestrian_id=identifiers[1])
        if self.calibration_id is None:
            return PairRisk("UNKNOWN", ("uncalibrated_camera",), **base)
        if (not isinstance(forklift, RiskObject) or not isinstance(pedestrian, RiskObject)
                or forklift.label != "forklift" or pedestrian.label != "pedestrian"
                or any(not isinstance(identity, str) or not identity for identity in identifiers)
                or identifiers[0] == identifiers[1]):
            return PairRisk("UNKNOWN", ("missing_or_invalid_pair_identity_or_class",), **base)
        fork_state, fork_error = self._state(forklift, timestamp_s)
        person_state, person_error = self._state(pedestrian, timestamp_s)
        errors = tuple(f"{label}:{error}" for label, error in (("forklift", fork_error), ("pedestrian", person_error)) if error)
        if errors:
            return PairRisk("UNKNOWN", errors, **base)
        relative = person_state["position"] - fork_state["position"]
        velocity = person_state["velocity"] - fork_state["velocity"]
        radius = self.config.forklift_radius_m + self.config.pedestrian_radius_m
        uncertainty = fork_state["uncertainty_now"] + person_state["uncertainty_now"]
        growth = fork_state["growth"] + person_state["growth"]
        unbounded, tca, distance = closest_approach(relative, velocity, self.config.horizon_s)
        clearance_time, clearance = minimum_clearance(relative, velocity, radius + uncertainty, growth, self.config.horizon_s)
        nominal_ttc = first_contact_time(relative, velocity, radius, self.config.horizon_s)
        possible_ttc = first_contact_time(relative, velocity, radius + uncertainty, self.config.horizon_s, growth)
        caution_time = first_contact_time(relative, velocity, radius + uncertainty + self.config.caution_clearance_m,
                                          self.config.horizon_s, growth)
        if possible_ttc is not None:
            level = "HIGH" if possible_ttc <= self.config.high_ttc_s + 1e-9 else "CAUTION"
            reasons = ("possible_footprint_contact_soon" if level == "HIGH" else "possible_footprint_contact_within_horizon",)
        elif caution_time is not None:
            level, reasons = "CAUTION", ("uncertainty_adjusted_near_miss_margin",)
        else:
            level, reasons = "LOW", ("no_modelled_conflict_within_horizon_not_a_safety_guarantee",)
        location_time = possible_ttc if possible_ttc is not None else clearance_time
        midpoint = ((fork_state["position"] + fork_state["velocity"] * location_time
                     + person_state["position"] + person_state["velocity"] * location_time) / 2)
        return PairRisk(level, reasons, **base, relative_position_m=tuple(relative), relative_velocity_m_s=tuple(velocity),
                        current_center_distance_m=float(np.linalg.norm(relative)), unconstrained_tca_s=unbounded,
                        tca_s=tca, minimum_center_distance_m=distance, nominal_clearance_m=distance - radius,
                        uncertainty_minimum_time_s=clearance_time, uncertainty_adjusted_clearance_m=clearance,
                        ttc_s=nominal_ttc, uncertainty_ttc_s=possible_ttc,
                        ttc_status="possible_contact_within_horizon" if possible_ttc is not None else "no_contact_within_horizon",
                        uncertainty_radius_now_m=uncertainty, uncertainty_growth_m_s=growth,
                        forklift_at_tca_m=tuple(fork_state["position"] + fork_state["velocity"] * tca),
                        pedestrian_at_tca_m=tuple(person_state["position"] + person_state["velocity"] * tca),
                        predicted_conflict_midpoint_m=tuple(midpoint) if level != "LOW" else None,
                        predicted_conflict_timestamp_s=timestamp_s + location_time if level != "LOW" else None)

    def evaluate_scene(self, objects: tuple[RiskObject, ...], timestamp_s: float) -> SceneRisk:
        """Evaluate all supplied cross-class pairs; unknown evidence prevents an aggregate LOW and empty scenes are UNKNOWN."""
        if not math.isfinite(timestamp_s) or timestamp_s < 0:
            raise ValueError("Risk time must be finite nonnegative seconds.")
        if (any(not isinstance(item, RiskObject) or item.label not in ("forklift", "pedestrian")
                or not isinstance(item.object_id, str) or not item.object_id for item in objects)
                or len({item.object_id for item in objects}) != len(objects)):
            return SceneRisk("UNKNOWN", ("invalid_or_duplicate_object_metadata",), ())
        pairs = tuple(self.evaluate(forklift, pedestrian, timestamp_s)
                      for forklift in objects if forklift.label == "forklift"
                      for pedestrian in objects if pedestrian.label == "pedestrian")
        if not pairs:
            return SceneRisk("UNKNOWN", ("no_supplied_cross_class_pairs_not_evidence_of_safety",), ())
        unknown = any(pair.level == "UNKNOWN" for pair in pairs)
        level = ("HIGH" if any(pair.level == "HIGH" for pair in pairs) else "UNKNOWN" if unknown
                 else "CAUTION" if any(pair.level == "CAUTION" for pair in pairs) else "LOW")
        return SceneRisk(level, ("unknown_pairs_present",) if unknown else ("supplied_objects_only_not_scene_coverage",), pairs)
