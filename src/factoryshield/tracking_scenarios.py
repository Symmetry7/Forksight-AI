"""Generate deterministic geometric video sequences with exact identities and separately perturbed detections."""

import random

import cv2
import numpy as np


SCENARIO_NAMES = ("multiple_cross_class", "same_class_crossing", "occlusion_and_misses",
                  "stationary_reappearance", "long_occlusion", "crowded_scale_change")


def make_sequence(name: str, seed: int = 42) -> dict:
    """Create analytic measured boxes plus known detection misses, low scores and false positives, without a model."""
    if name not in SCENARIO_NAMES:
        raise ValueError(f"Unknown synthetic scenario: {name}")
    generator = random.Random(seed)
    frames = []
    length = 100 if name == "crowded_scale_change" else 80
    for number in range(1, length + 1):
        targets, detections = [], []
        if name == "same_class_crossing":
            objects = [(1, "person", 45 + number * 5, 185, 44, 85),
                       (2, "person", 525 - number * 5, 185, 44, 85)]
        elif name == "crowded_scale_change":
            objects = [(identity, "person" if identity % 2 else "forklift",
                        18 + ((identity - 1) % 4) * 145 + number * (0.4 if identity % 2 else -0.3),
                        20 + ((identity - 1) // 4) * 110,
                        (35 if identity % 2 else 65 + number * 0.3), 70)
                       for identity in range(1, 17)]
        elif name == "stationary_reappearance":
            objects = [(1, "person", 100, 150, 45, 90), (2, "forklift", 320, 220, 100, 65)]
            if number < 12 or number > 68:
                objects = []
        else:
            step = 4 if name == "multiple_cross_class" else 2
            objects = [(1, "person", 65 + number * step, 150, 45, 90),
                       (2, "forklift", 390 - number * step, 165, 110, 65),
                       (3, "person", 480, 300, 45, 90)]
        for identity, label, left, top, width, height in objects:
            box = [round(left), round(top), round(left + width), round(top + height)]
            targets.append({"id": identity, "label": label, "box": box})
            missed = (name == "occlusion_and_misses" and identity == 1 and 32 <= number <= 37
                      or name == "long_occlusion" and identity == 3 and 20 <= number <= 58
                      or name == "stationary_reappearance" and identity == 2 and 32 <= number <= 38
                      or name == "crowded_scale_change" and generator.random() < 0.06)
            if missed:
                continue
            low = (name == "occlusion_and_misses" and identity == 2 and 17 <= number <= 25
                   or name == "crowded_scale_change" and generator.random() < 0.15)
            jitter = generator.randint(-1, 1)
            detections.append({"label": label, "confidence": 0.2 if low else 0.9,
                               "box": [box[0] + jitter, box[1], box[2] + jitter, box[3]]})
        if name == "occlusion_and_misses" and 52 <= number <= 55:
            detections.append({"label": "forklift", "confidence": 0.75, "box": [400, 25, 465, 65]})
        generator.shuffle(detections)
        frames.append({"frame": number, "timestamp_s": (number - 1) / 10,
                       "ground_truth": targets, "detections": detections})
    return {"schema_version": 1, "name": name, "kind": "synthetic", "seed": seed,
            "fps": 10, "width": 640, "height": 480, "frames": frames,
            "ground_truth_source": "Exact analytic geometry/identities, not manually annotated real CCTV",
            "license": "ForkSight AI-generated geometric fixtures; no external imagery",
            "limitations": "Partial occluders/missed detections keep GT boxes evaluable. No physical depth, motion prediction, warehouse provenance or realism claimed."}


def render_frame(sequence: dict, frame: dict) -> np.ndarray:
    """Render exact synthetic objects/partial occluders for previews, never detector-derived ground truth."""
    canvas = np.full((sequence["height"], sequence["width"], 3), 35, np.uint8)
    for target in frame["ground_truth"]:
        left, top, right, bottom = target["box"]
        color = (75, 155, 65) if target["label"] == "person" else (25, 130, 200)
        cv2.rectangle(canvas, (left, top), (right, bottom), color, -1)
        cv2.putText(canvas, f"GT {target['id']}", (left, max(18, top - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (200, 200, 200), 1, cv2.LINE_AA)
    if sequence["name"] == "occlusion_and_misses" and 30 <= frame["frame"] <= 39:
        cv2.rectangle(canvas, (135, 175), (200, 290), (95, 95, 95), -1)
    cv2.putText(canvas, f"SYNTHETIC {sequence['name']} frame {frame['frame']}", (8, 460),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas
