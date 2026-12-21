"""Independent analytic two-object GT and dense-time contact oracle; does not import collision-risk mathematics."""

import math

import numpy as np


SCENARIOS = ("crossing", "parallel", "approaching", "stationary_target", "stationary_clear",
             "diverging", "near_miss", "close_near_miss", "unexpected_turn", "occluded_crossing", "existing_overlap")
TRUE_RADII_M = {"forklift": 1.0, "pedestrian": 0.35}


def scenario_state(name: str, timestamp_s: float) -> tuple[tuple, tuple]:
    """Return independently prescribed (position, velocity) states; paths through nine seconds stay on the virtual floor."""
    if name not in SCENARIOS or not math.isfinite(timestamp_s) or timestamp_s < 0:
        raise ValueError("Require a known conflict scenario and nonnegative finite time.")
    if name in ("crossing", "occluded_crossing"):
        return ((3 + 0.6 * timestamp_s, 8), (0.6, 0)), ((6, 11 - 0.6 * timestamp_s), (0, -0.6))
    if name == "parallel":
        return ((2 + 0.5 * timestamp_s, 5), (0.5, 0)), ((2 + 0.5 * timestamp_s, 8), (0.5, 0))
    if name == "approaching":
        return ((2 + 0.5 * timestamp_s, 8), (0.5, 0)), ((8 - 0.5 * timestamp_s, 8), (-0.5, 0))
    if name == "stationary_target":
        return ((2 + 0.6 * timestamp_s, 8), (0.6, 0)), ((6.5, 8), (0, 0))
    if name == "stationary_clear":
        return ((4, 6), (0, 0)), ((8, 10), (0, 0))
    if name == "diverging":
        return ((6 - 0.35 * timestamp_s, 7), (-0.35, 0)), ((8 + 0.3 * timestamp_s, 9), (0.3, 0))
    if name in ("near_miss", "close_near_miss"):
        height = 9.0 if name == "near_miss" else 8.6
        return ((2 + 0.6 * timestamp_s, 7), (0.6, 0)), ((5, height), (0, 0))
    if name == "unexpected_turn":
        forklift = (((2 + 0.6 * timestamp_s, 6), (0.6, 0)) if timestamp_s < 3
                    else ((3.8, 6 + 0.6 * (timestamp_s - 3)), (0, 0.6)))
        return forklift, ((3.8, 8.5), (0, 0))
    return ((6, 8), (0, 0)), ((6.5, 8), (0, 0))


def pedestrian_missing(name: str, timestamp_s: float) -> bool:
    """Withhold pedestrian observations around an actual crossing conflict while keeping evaluation GT explicit."""
    return name == "occluded_crossing" and 3 <= timestamp_s < 4.2


def oracle_clearance(name: str, timestamp_s: float) -> float:
    """Compute actual synthetic disc clearance directly from prescribed positions and fixed simulation body radii."""
    forklift, pedestrian = scenario_state(name, timestamp_s)
    return math.dist(forklift[0], pedestrian[0]) - sum(TRUE_RADII_M.values())


def oracle_contact_time(name: str, start_s: float, end_s: float, step_s: float = 0.002) -> float | None:
    """Find first GT contact by dense temporal sampling then bisection, independently of TCA/quadratic TTC code."""
    if not 0 <= start_s <= end_s or not math.isfinite(end_s) or not 0 < step_s <= 0.01:
        raise ValueError("Require a finite forward time interval and a positive oracle step <= .01s.")
    previous = start_s
    if oracle_clearance(name, previous) <= 0:
        return start_s
    samples = max(1, math.ceil((end_s - start_s) / step_s))
    for timestamp in np.linspace(start_s, end_s, samples + 1)[1:]:
        if oracle_clearance(name, float(timestamp)) <= 0:
            lower, upper = previous, float(timestamp)
            for _ in range(35):
                middle = (lower + upper) / 2
                if oracle_clearance(name, middle) <= 0:
                    upper = middle
                else:
                    lower = middle
            return upper
        previous = float(timestamp)
    return None
