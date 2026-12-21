"""Dependency-free, authoritative metre/second warehouse timelines shared with Blender 4.1 Python."""

import math


FPS = 24
DURATION_S = 18
FRAME_COUNT = FPS * DURATION_S
FLOOR_SIZE_M = (24, 18)
SCENARIOS = {
    "normal": ("Normal operation", "Separated loading and pedestrian routes."),
    "crossing": ("Pedestrian crossing", "A forklift yields before a marked crossing."),
    "near_miss": ("Near miss", "A worker clears the crossing just ahead of the vehicle."),
    "conflict": ("Collision course", "Converging routes, followed by a scripted hold; no impact physics."),
    "blind_aisle": ("Obstructed aisle", "A forklift emerges from inventory into the main aisle."),
    "direction_change": ("Unexpected turn", "A worker changes direction through a smooth turn."),
    "multiple": ("Mixed traffic", "Two forklifts and three workers share the warehouse."),
    "stationary": ("Stationary forklift", "A parked forklift beside an active pedestrian route."),
    "low_light": ("Low light / occlusion", "Reduced illumination and rack occlusion challenge visibility."),
}
RACKS = [
    {"id": f"R-{row}-{column}", "x": 2 + column * 5.4, "y": vertical, "width": 3.8, "depth": 1.5, "height": 4.7}
    for row, vertical in enumerate((13.6, 16.6)) for column in range(4)
] + [{"id": "R-BLIND", "x": 4.6, "y": 10.8, "width": 3.8, "depth": 1.5, "height": 4.7}]


def hermite(keys, timestamp_s):
    """Sample C1 Hermite waypoints, returning analytic position and velocity without frame-rate dependence."""
    if timestamp_s <= keys[0][0]:
        return tuple(keys[0][1:3]), tuple(keys[0][3:5])
    if timestamp_s >= keys[-1][0]:
        return tuple(keys[-1][1:3]), tuple(keys[-1][3:5])
    for start, end in zip(keys, keys[1:]):
        if start[0] <= timestamp_s <= end[0]:
            duration = end[0] - start[0]
            fraction = (timestamp_s - start[0]) / duration
            basis = (2 * fraction ** 3 - 3 * fraction ** 2 + 1, fraction ** 3 - 2 * fraction ** 2 + fraction,
                     -2 * fraction ** 3 + 3 * fraction ** 2, fraction ** 3 - fraction ** 2)
            derivative = (6 * fraction ** 2 - 6 * fraction, 3 * fraction ** 2 - 4 * fraction + 1,
                          -6 * fraction ** 2 + 6 * fraction, 3 * fraction ** 2 - 2 * fraction)
            values = [start[1:3], [value * duration for value in start[3:5]], end[1:3],
                      [value * duration for value in end[3:5]]]
            position = tuple(sum(basis[index] * values[index][axis] for index in range(4)) for axis in range(2))
            velocity = tuple(sum(derivative[index] * values[index][axis] for index in range(4)) / duration for axis in range(2))
            return position, velocity
    raise ValueError("Timeline does not cover timestamp")


def actor_paths(scenario):
    """Define each independently selectable authored scenario; actor IDs are exact synthetic identities."""
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown warehouse scenario: {scenario}")
    vehicle = [(0, 3, 8.5, 0, 0), (3, 5, 8.5, 1, 0), (14, 16, 8.5, 1, 0), (18, 18, 8.5, 0, 0)]
    worker = [(0, 12, 3, 0, 0), (3, 12, 4.5, 0, .7), (14, 12, 12.2, 0, .7), (18, 12, 13.5, 0, 0)]
    if scenario == "normal":
        worker = [(0, 4, 3.5, 0, 0), (3, 5.5, 3.5, .7, 0), (14, 13.2, 3.5, .7, 0), (18, 14.5, 3.5, 0, 0)]
    elif scenario == "crossing":
        vehicle = [(0, 3, 8.5, 0, 0), (3, 5, 8.5, 1, 0), (7, 8.2, 8.5, 0, 0),
                   (12, 8.2, 8.5, 0, 0), (15, 10.2, 8.5, 1, 0), (18, 13.2, 8.5, 1, 0)]
    elif scenario == "near_miss":
        worker = [(0, 12, 5, 0, 0), (2, 12, 5.9, 0, .9), (12, 12, 14.9, 0, .9), (18, 12, 17, 0, 0)]
    elif scenario == "conflict":
        vehicle = [(0, 3, 8.5, 0, 0), (3, 5, 8.5, 1.2, 0), (6.6, 9, 8.5, .65, 0),
                   (7.5, 9.3, 8.5, 0, 0), (18, 9.3, 8.5, 0, 0)]
        worker = [(0, 12, 3.5, 0, 0), (3, 12, 5.2, 0, .8), (7.1, 12, 8.3, 0, .35),
                  (8, 12, 8.5, 0, 0), (18, 12, 8.5, 0, 0)]
    elif scenario in ("blind_aisle", "low_light"):
        vehicle = [(0, 6, 13, 0, 0), (3, 6, 11.8, 0, -.7), (6, 6.5, 9.3, .5, -.6),
                   (9, 9, 8.5, 1, 0), (15, 15, 8.5, 1, 0), (18, 16.5, 8.5, 0, 0)]
        worker = [(0, 13, 3, 0, 0), (3, 13, 4.5, 0, .7), (14, 13, 12.2, 0, .7), (18, 13, 13.5, 0, 0)]
    elif scenario == "direction_change":
        worker = [(0, 16, 3.5, 0, 0), (3, 14.5, 3.5, -.8, 0), (6, 12.2, 4, -.5, .6),
                  (9, 12, 6.4, 0, .85), (15, 12, 11.5, 0, .85), (18, 12, 12.8, 0, 0)]
    elif scenario == "stationary":
        vehicle = [(0, 8, 8.5, 0, 0), (18, 8, 8.5, 0, 0)]
    paths = [("SIM-F01", "forklift", vehicle), ("SIM-P01", "pedestrian", worker)]
    if scenario == "multiple":
        paths.extend([
            ("SIM-F02", "forklift", [(0, 20, 11.5, 0, 0), (3, 18.5, 11.5, -.8, 0), (15, 8.9, 11.5, -.8, 0), (18, 7.7, 11.5, 0, 0)]),
            ("SIM-P02", "pedestrian", [(0, 20, 3.5, 0, 0), (3, 18.5, 3.5, -.65, 0), (15, 10.7, 3.5, -.65, 0), (18, 9.7, 3.5, 0, 0)]),
            ("SIM-P03", "pedestrian", [(0, 18, 14.5, 0, 0), (3, 18, 13, 0, -.65), (15, 18, 5.2, 0, -.65), (18, 18, 4.2, 0, 0)]),
        ])
    return paths


def footprint(position, yaw, label):
    """Return the oriented actor footprint polygon, including forklift tines but not empty circular corners."""
    vertices = [(-1.2, -.66), (1.05, -.66), (2.15, -.52), (2.15, .52), (1.05, .66), (-1.2, .66)] if label == "forklift" else [
        (.28 * math.cos(index * math.tau / 12), .28 * math.sin(index * math.tau / 12)) for index in range(12)]
    cosine, sine = math.cos(yaw), math.sin(yaw)
    return [[position[0] + horizontal * cosine - vertical * sine, position[1] + horizontal * sine + vertical * cosine]
            for horizontal, vertical in vertices]


def sample(scenario, timestamp_s):
    """Sample exact frame poses, orientation and analytic velocity from the sole authoritative timeline."""
    if not math.isfinite(timestamp_s) or not 0 <= timestamp_s <= DURATION_S:
        raise ValueError("Timestamp must lie within the authored clip")
    actors = []
    for identifier, label, keys in actor_paths(scenario):
        position, velocity = hermite(keys, timestamp_s)
        direction = velocity
        if math.hypot(*direction) < .01:
            nearby = min(DURATION_S, timestamp_s + .05) if timestamp_s < keys[1][0] else max(0, timestamp_s - .05)
            _, direction = hermite(keys, nearby)
            if math.hypot(*direction) < .001:
                segments = [(first, second) for first, second in zip(keys, keys[1:]) if math.dist(first[1:3], second[1:3]) > .01]
                candidates = [segment for segment in segments if segment[0][0] <= timestamp_s] or segments[:1]
                if candidates:
                    first, second = candidates[-1]
                    direction = (second[1] - first[1], second[2] - first[2])
        yaw = math.atan2(direction[1], direction[0]) if math.hypot(*direction) > .001 else 0
        actors.append({"id": identifier, "label": label, "world_position_m": [*position, 0.0],
                       "position_m": list(position), "ground_contact_m": [*position, 0.0],
                       "velocity_m_s": list(velocity), "yaw_rad": yaw, "speed_m_s": math.hypot(*velocity),
                       "footprint_m": footprint(position, yaw, label)})
    return actors
