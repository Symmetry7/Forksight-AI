"""Analytic metric trajectories independent of observed pixels and motion-estimation code."""

import math

import numpy as np


SCENARIOS = ("constant_regular", "constant_irregular", "stationary", "accelerating",
             "turn", "stop_start", "occlusion_irregular")


def trajectory_state(name: str, timestamp_s: float) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return exact position/instantaneous velocity, including future GT never supplied to the estimators."""
    if name not in SCENARIOS or not math.isfinite(timestamp_s) or timestamp_s < 0:
        raise ValueError("Require a known scenario and finite nonnegative time.")
    if name == "stationary":
        return (7.0, 9.0), (0.0, 0.0)
    if name == "accelerating":
        return (2 + 0.15 * timestamp_s + 0.03 * timestamp_s ** 2, 3 + 0.3 * timestamp_s), (0.15 + 0.06 * timestamp_s, 0.3)
    if name == "turn":
        if timestamp_s < 4:
            return (2 + 0.6 * timestamp_s, 5.0), (0.6, 0.0)
        return (4.4, 5 + 0.6 * (timestamp_s - 4)), (0.0, 0.6)
    if name == "stop_start":
        moving_time = min(timestamp_s, 3) + max(0, timestamp_s - 5)
        velocity = (0.0, 0.0) if 3 <= timestamp_s < 5 else (0.55, 0.35)
        return (2 + 0.55 * moving_time, 3 + 0.35 * moving_time), velocity
    return (2 + 0.45 * timestamp_s, 3 + 0.5 * timestamp_s), (0.45, 0.5)


def observation_times(name: str, seed: int = 42) -> tuple[float, ...]:
    """Generate capture times through eight seconds, either 10 Hz or seeded irregular 60–180 ms intervals."""
    if name not in SCENARIOS:
        raise ValueError("Unknown trajectory scenario.")
    if "irregular" not in name:
        return tuple(index / 10 for index in range(81))
    generator = np.random.default_rng(seed)
    times = [0.0]
    while True:
        following = times[-1] + float(generator.uniform(0.06, 0.18))
        if following > 8:
            break
        times.append(following)
    return tuple(times)


def is_occluded(name: str, timestamp_s: float) -> bool:
    """Remove actual measurements during short and long gaps while keeping analytic GT available to evaluation only."""
    return name == "occlusion_irregular" and (2 <= timestamp_s < 2.3 or 4 <= timestamp_s < 5.2)
