"""Explicit industrial taxonomy, anonymous session counts and conservative camera-cut detection."""

from collections import Counter
import math

import cv2
import numpy as np


CLASS_ALIASES = {
    'person': 'pedestrian', 'pedestrian': 'pedestrian', 'worker': 'pedestrian',
    'forklift': 'forklift', 'pallet truck': 'pallet_truck', 'pallet_truck': 'pallet_truck',
    'industrial transport vehicle': 'industrial_vehicle', 'industrial_vehicle': 'industrial_vehicle',
    'mobile heavy machinery': 'heavy_machinery', 'heavy_machinery': 'heavy_machinery',
    'pallet': 'pallet', 'loaded pallet': 'loaded_pallet', 'loaded_pallet': 'loaded_pallet',
    'industrial material load': 'material_load', 'material_load': 'material_load',
    'large industrial container': 'container', 'container': 'container',
    'suspended load': 'suspended_load', 'suspended_load': 'suspended_load',
    'crane hook': 'crane_hook', 'crane_hook': 'crane_hook',
}
INDUSTRIAL_CLASSES = tuple(dict.fromkeys(CLASS_ALIASES.values()))
ASSET_CLASSES = tuple(label for label in INDUSTRIAL_CLASSES if label != 'pedestrian')
GROUND_HAZARDS = ('forklift', 'pallet_truck', 'industrial_vehicle', 'heavy_machinery',
                  'loaded_pallet', 'material_load', 'container')
PREFIXES = dict(zip(INDUSTRIAL_CLASSES, ('P', 'F', 'PT', 'IV', 'HM', 'PL', 'LP', 'ML', 'C', 'SL', 'CH')))


def canonical_class(name):
    """Never infer a forklift or industrial asset class from generic COCO car/truck labels."""
    return CLASS_ALIASES.get(str(name).strip().casefold())


def motion_state(obj, threshold=.15):
    """Use supported metric velocity only; apparent pixel displacement is not physical equipment motion."""
    speed = obj.get('speed_m_s')
    if not obj.get('observed') or not obj.get('reliable') or not isinstance(speed, (int, float)) or not math.isfinite(speed):
        return 'unknown'
    return 'moving' if speed >= threshold else 'stationary'


class SessionCounts:
    """Keep visible observations separate from cumulative confirmed track IDs, not unique people."""

    def __init__(self):
        self.seen = {}

    def update(self, objects, interactions=()):
        visible = [obj for obj in objects if obj.get('observed')]
        for obj in visible:
            self.seen[obj['id']] = obj['label']
        by_class = Counter(obj['label'] for obj in visible)
        cumulative = Counter(self.seen.values())
        active = [pair for pair in interactions if pair['level'] in ('HIGH', 'CAUTION')]
        zone_workers = {pair['pedestrian_id'] for pair in interactions if pair.get('zone_id') and pair.get('inside_zone') is True}
        return {
            'visible_by_class': {label: by_class[label] for label in INDUSTRIAL_CLASSES},
            'confirmed_tracks_by_class': {label: cumulative[label] for label in INDUSTRIAL_CLASSES},
            'visible_workers': by_class['pedestrian'],
            'visible_assets': sum(by_class[label] for label in ASSET_CLASSES),
            'visible_hazardous_assets': sum(by_class[label] for label in GROUND_HAZARDS + ('suspended_load', 'crane_hook')),
            'moving_assets': sum(obj['label'] in ASSET_CLASSES and motion_state(obj) == 'moving' for obj in visible),
            'assets_with_unknown_motion': sum(obj['label'] in ASSET_CLASSES and motion_state(obj) == 'unknown' for obj in visible),
            'workers_in_zones': len(zone_workers),
            'workers_at_risk': len({pair['pedestrian_id'] for pair in active}),
            'active_risk_events': len(active),
            'scope': 'Confirmed session-local track IDs, not unique people/assets; ID switches can inflate cumulative counts.',
        }


class CameraCutDetector:
    """Flag abrupt appearance changes; reset identity/motion rather than bridge unrelated cameras."""

    def __init__(self):
        self.previous = None

    def update(self, frame):
        small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        histogram = cv2.calcHist([cv2.cvtColor(small, cv2.COLOR_BGR2HSV)], [0, 1, 2], None,
                                [8, 4, 4], [0, 180, 0, 256, 0, 256])
        cv2.normalize(histogram, histogram, norm_type=cv2.NORM_L1)
        current = (gray, histogram)
        cut = False
        if self.previous is not None:
            difference = float(np.abs(gray.astype(np.float32) - self.previous[0]).mean()) / 255
            distance = cv2.compareHist(histogram, self.previous[1], cv2.HISTCMP_BHATTACHARYYA)
            cut = difference > .35 and distance > .65
        self.previous = current
        return cut
