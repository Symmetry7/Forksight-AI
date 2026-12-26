"""Generalize the existing tested ground-plane mathematics without pretending to estimate mass or load height."""

from dataclasses import asdict, replace
import math

import cv2
import numpy as np

from factoryshield.collision_risk import CollisionRiskEngine, RiskConfig, RiskObject, first_contact_time
from factoryshield.industrial import GROUND_HAZARDS


def validate_zone(zone):
    """Accept bounded convex floor polygons with explicit identity/category/physical assumptions."""
    points = np.asarray(zone['points_m'], dtype=np.float32)
    if (points.ndim != 2 or points.shape[1] != 2 or not 3 <= len(points) <= 16
            or not np.isfinite(points).all() or np.abs(points).max() > 10000
            or not cv2.isContourConvex(points) or abs(cv2.contourArea(points)) < .01):
        raise ValueError('Zones require 3–16 finite, ordered convex floor points with positive area.')
    return points


def zone_entry_time(position, velocity, polygon, radius, growth, horizon):
    """First swept growing-circle contact with a convex polygon, testing edge interiors and vertices."""
    position, velocity = np.asarray(position, float), np.asarray(velocity, float)
    if cv2.pointPolygonTest(polygon, tuple(position), True) >= -radius:
        return 0.0
    candidates = []
    for index, start in enumerate(polygon):
        finish = polygon[(index + 1) % len(polygon)]
        edge = finish.astype(float) - start
        length = float(np.linalg.norm(edge))
        if length <= 1e-9:
            continue
        normal = np.array([-edge[1], edge[0]]) / length
        distance = float((position - start) @ normal)
        rate = float(velocity @ normal)
        for sign in (-1, 1):
            denominator = rate - sign * growth
            if abs(denominator) < 1e-12:
                continue
            moment = (sign * radius - distance) / denominator
            if 0 <= moment <= horizon:
                along = float((position + velocity * moment - start) @ edge) / length ** 2
                if 0 <= along <= 1:
                    candidates.append(moment)
        moment = first_contact_time(position - start, velocity, radius, horizon, growth)
        if moment is not None:
            candidates.append(moment)
    return min(candidates) if candidates else None


class IndustrialRiskEngine:
    """Evaluate anonymous worker/asset pairs and measured exclusion zones with fail-closed evidence gates."""

    def __init__(self, calibration, config=None, *, asset_radii=None, zones=()):
        self.config = config or RiskConfig()
        self.engine = CollisionRiskEngine(calibration, self.config)
        self.asset_radii = {'forklift': self.config.forklift_radius_m, **(asset_radii or {})}
        if any(label not in GROUND_HAZARDS or not math.isfinite(radius) or not .1 <= radius <= 10
               for label, radius in self.asset_radii.items()):
            raise ValueError('Configure ground-asset radii from 0.1 to 10 metres for recognized classes only.')
        self.asset_engines = {label: CollisionRiskEngine(calibration, replace(self.config, forklift_radius_m=radius))
                              for label, radius in self.asset_radii.items()}
        if len(zones) > 16 or len({zone['id'] for zone in zones}) != len(zones):
            raise ValueError('Use at most 16 uniquely identified zones.')
        self.zones = [(zone, validate_zone(zone)) for zone in zones]

    def _zone_pair(self, worker, zone, polygon, timestamp):
        base = {'timestamp_s': timestamp, 'horizon_s': self.config.horizon_s,
                'forklift_id': zone['id'], 'hazard_id': zone['id'], 'hazard_category': zone['kind'],
                'pedestrian_id': worker.object_id, 'zone_id': zone['id'], 'inside_zone': None,
                'ttc_s': None, 'uncertainty_ttc_s': None, 'ttc_status': 'unavailable', 'current_center_distance_m': None,
                'scope': 'Conditional ground-plane exclusion-zone contact; not 3D load height or accident probability.'}
        if self.engine.calibration_id is None:
            return {**base, 'level': 'UNKNOWN', 'reasons': ['uncalibrated_camera']}
        if not zone.get('plane_confirmed'):
            return {**base, 'level': 'UNKNOWN', 'reasons': ['zone_plane_assumption_unconfirmed']}
        if any(cv2.pointPolygonTest(self.engine._hull, tuple(map(float, point)), True) < -1e-6 for point in polygon):
            return {**base, 'level': 'UNKNOWN', 'reasons': ['zone_outside_calibrated_support']}
        state, error = self.engine._state(worker, timestamp)
        if error:
            return {**base, 'level': 'UNKNOWN', 'reasons': [f'pedestrian:{error}']}
        radius = self.config.pedestrian_radius_m + state['uncertainty_now']
        entry = zone_entry_time(state['position'], state['velocity'], polygon, radius,
                                state['growth'], self.config.horizon_s)
        nominal_entry = zone_entry_time(state['position'], state['velocity'], polygon,
                                       self.config.pedestrian_radius_m, 0, self.config.horizon_s)
        inside = cv2.pointPolygonTest(polygon, tuple(state['position']), True) >= 0
        level = 'LOW' if entry is None else 'HIGH' if entry <= self.config.high_ttc_s else 'CAUTION'
        return {**base, 'level': level, 'inside_zone': inside, 'ttc_s': nominal_entry, 'uncertainty_ttc_s': entry,
                'ttc_status': 'no_contact_within_horizon' if entry is None else 'possible_contact_within_horizon',
                'reasons': ['no_predicted_zone_contact_not_a_safety_guarantee' if entry is None else 'predicted_exclusion_zone_contact'],
                'zone_clearance_m': -cv2.pointPolygonTest(polygon, tuple(state['position']), True)}

    def evaluate_scene(self, objects, timestamp):
        if not math.isfinite(timestamp) or timestamp < 0:
            raise ValueError('Risk timestamp must be finite and nonnegative.')
        if len({item.object_id for item in objects}) != len(objects):
            return {'level': 'UNKNOWN', 'pairs': [], 'reasons': ['invalid_or_duplicate_object_metadata']}
        workers = [item for item in objects if item.label == 'pedestrian']
        assets = [item for item in objects if item.label in GROUND_HAZARDS + ('suspended_load', 'crane_hook')]
        if len(objects) > 64 or len(workers) * (len(assets) + len(self.zones)) > 256:
            raise ValueError('Industrial analysis is bounded to 64 objects and 256 worker–hazard pairs.')
        pairs = []
        for worker in workers:
            for asset in assets:
                radius = self.asset_radii.get(asset.label)
                if radius is None:
                    pair = {'level': 'UNKNOWN', 'reasons': ['hazard_footprint_or_ground_contact_unverified'],
                            'timestamp_s': timestamp, 'horizon_s': self.config.horizon_s,
                            'forklift_id': asset.object_id, 'pedestrian_id': worker.object_id, 'ttc_s': None}
                else:
                    pair = asdict(self.asset_engines[asset.label].evaluate(replace(asset, label='forklift'), worker, timestamp))
                pairs.append({**pair, 'hazard_id': asset.object_id, 'hazard_category': asset.label, 'zone_id': None})
            pairs.extend(self._zone_pair(worker, zone, polygon, timestamp) for zone, polygon in self.zones)
        levels = [pair['level'] for pair in pairs]
        level = 'HIGH' if 'HIGH' in levels else 'UNKNOWN' if not levels or 'UNKNOWN' in levels else 'CAUTION' if 'CAUTION' in levels else 'LOW'
        return {'level': level, 'pairs': pairs, 'reasons': ['no_supplied_cross_class_pairs_not_evidence_of_safety'] if not pairs
                else ['unknown_pairs_present'] if 'UNKNOWN' in levels else ['supplied_objects_only_not_scene_coverage']}
