"""Class-aware identity and CLEAR-style tracking diagnostics for explicit, fully annotated sequences."""

from collections import Counter
import math

import numpy as np

from factoryshield.detection import Detection, TARGET_LABELS


def validate_sequence(sequence: dict) -> None:
    """Validate consecutive timestamps, finite detections and complete identity annotations without inferring missing GT."""
    if sequence.get("schema_version") != 1 or sequence.get("kind") not in ("synthetic", "annotated", "detections_only"):
        raise ValueError("Expected schema_version 1 and explicit synthetic/annotated/detections_only kind.")
    fps = sequence["fps"]
    if not math.isfinite(fps) or fps <= 0 or not sequence["frames"]:
        raise ValueError("A sequence needs positive FPS and at least one explicit frame.")
    labels, previous_time = {}, -1.0
    for index, frame in enumerate(sequence["frames"], 1):
        timestamp = frame["timestamp_s"]
        if frame["frame"] != index or not math.isfinite(timestamp) or timestamp < 0 or timestamp <= previous_time:
            raise ValueError("Sequence frames must be consecutive from 1, with increasing nonnegative timestamps.")
        previous_time = timestamp
        if sequence["kind"] != "detections_only" and "ground_truth" not in frame:
            raise ValueError("Every annotated frame must explicitly provide ground_truth, even when empty.")
        for collection in ("detections", "ground_truth"):
            if collection not in frame:
                if collection == "detections":
                    raise ValueError("Every frame needs a detections list, including missed/empty frames.")
                continue
            seen = set()
            for item in frame[collection]:
                box = item["box"]
                if (item["label"] not in ("person", "pedestrian", "forklift") or len(box) != 4
                        or not np.isfinite(box).all() or box[2] <= box[0] or box[3] <= box[1]):
                    raise ValueError("Require canonical classes and finite, positive-area xyxy pixel boxes.")
                if collection == "detections":
                    if not math.isfinite(item["confidence"]) or not 0 <= item["confidence"] <= 1:
                        raise ValueError("Detection scores must be finite probabilities.")
                else:
                    identity = item["id"]
                    if type(identity) is not int or identity < 1 or identity in seen:
                        raise ValueError("GT IDs must be positive integers, unique within each frame.")
                    seen.add(identity)
                    label = TARGET_LABELS[item["label"]]
                    if identity in labels and labels[identity] != label:
                        raise ValueError("A ground-truth identity cannot change semantic class.")
                    labels[identity] = label


def frame_detections(frame: dict) -> tuple[Detection, ...]:
    """Reconstruct immutable detector outputs so both adapters consume the same cached inputs."""
    return tuple(Detection(TARGET_LABELS[item["label"]], float(item["confidence"]), tuple(item["box"]))
                 for item in frame["detections"])


def overlap_matrix(truth: list[dict], predictions: list[dict]) -> np.ndarray:
    """Compute pairwise xyxy IoU in pixels, treating different semantic classes as impossible matches."""
    similarities = np.zeros((len(truth), len(predictions)), dtype=float)
    for truth_index, target in enumerate(truth):
        for prediction_index, prediction in enumerate(predictions):
            if TARGET_LABELS[target["label"]] != TARGET_LABELS[prediction["label"]]:
                continue
            target_box, predicted_box = target["box"], prediction["box"]
            width = max(0, min(target_box[2], predicted_box[2]) - max(target_box[0], predicted_box[0]))
            height = max(0, min(target_box[3], predicted_box[3]) - max(target_box[1], predicted_box[1]))
            intersection = width * height
            target_area = (target_box[2] - target_box[0]) * (target_box[3] - target_box[1])
            predicted_area = (predicted_box[2] - predicted_box[0]) * (predicted_box[3] - predicted_box[1])
            similarities[truth_index, prediction_index] = intersection / (target_area + predicted_area - intersection)
    return similarities


def maximum_assignment(scores: np.ndarray) -> list[tuple[int, int]]:
    """Find the optimal rectangular one-to-one maximum-weight assignment with the pinned LAP solver."""
    if not scores.size:
        return []
    from lap import lapjv

    assigned, _ = lapjv(np.ascontiguousarray(-scores, dtype=np.float64), extend_cost=True, return_cost=False)
    return [(row, int(column)) for row, column in enumerate(assigned) if column >= 0]


def score_class(frames: list[dict], predictions: list[list[dict]], label: str, iou_threshold: float) -> dict:
    """Count switches/fragments with continuity-aware frame matching and IDF1 with sequence-global identity matching."""
    truth_counts, prediction_counts, potential = Counter(), Counter(), Counter()
    last_identity, last_visible_matched, ever_matched, previous_frame_matches = {}, {}, set(), {}
    counts = {"true_positives": 0, "false_positives": 0, "false_negatives": 0,
              "id_switches": 0, "fragmentations": 0}
    for frame, outputs in zip(frames, predictions):
        targets = [item for item in frame["ground_truth"] if TARGET_LABELS[item["label"]] == label]
        outputs = [item for item in outputs if TARGET_LABELS[item["label"]] == label]
        truth_counts.update(item["id"] for item in targets)
        prediction_counts.update(item["id"] for item in outputs)
        similarities = overlap_matrix(targets, outputs)
        valid = similarities >= iou_threshold
        for truth_index, prediction_index in zip(*np.nonzero(valid)):
            potential[(targets[truth_index]["id"], outputs[prediction_index]["id"])] += 1
        scores = similarities.copy()
        for truth_index, target in enumerate(targets):
            for prediction_index, output in enumerate(outputs):
                if previous_frame_matches.get(target["id"]) == output["id"]:
                    scores[truth_index, prediction_index] += 1000
        scores[~valid] = 0
        matches = [(truth_index, prediction_index) for truth_index, prediction_index in maximum_assignment(scores)
                   if valid[truth_index, prediction_index]]
        current = {targets[truth_index]["id"]: outputs[prediction_index]["id"]
                   for truth_index, prediction_index in matches}
        counts["true_positives"] += len(matches)
        counts["false_positives"] += len(outputs) - len(matches)
        counts["false_negatives"] += len(targets) - len(matches)
        for target in targets:
            identity = target["id"]
            if identity in current:
                predicted_id = current[identity]
                if identity in last_identity and last_identity[identity] != predicted_id:
                    counts["id_switches"] += 1
                if identity in ever_matched and not last_visible_matched[identity]:
                    counts["fragmentations"] += 1
                ever_matched.add(identity)
                last_identity[identity] = predicted_id
            last_visible_matched[identity] = identity in current
        previous_frame_matches = current
    truth_ids, prediction_ids = sorted(truth_counts), sorted(prediction_counts)
    weights = np.asarray([[potential[(identity, prediction)] for prediction in prediction_ids]
                          for identity in truth_ids], dtype=float).reshape(len(truth_ids), len(prediction_ids))
    identity_tp = sum(int(weights[row, column]) for row, column in maximum_assignment(weights))
    counts.update({"gt_detections": sum(truth_counts.values()), "predicted_detections": sum(prediction_counts.values()),
                   "gt_identities": len(truth_ids), "predicted_identities": len(prediction_ids), "IDTP": identity_tp,
                   "IDFN": sum(truth_counts.values()) - identity_tp, "IDFP": sum(prediction_counts.values()) - identity_tp})
    return finalize_identity(counts)


def finalize_identity(counts: dict) -> dict:
    """Compute identity precision/recall/F1 from summed counts, returning null for entirely empty evaluation."""
    total = 2 * counts["IDTP"] + counts["IDFP"] + counts["IDFN"]
    return {**counts, "IDF1": 2 * counts["IDTP"] / total if total else None,
            "IDP": counts["IDTP"] / max(1, counts["IDTP"] + counts["IDFP"]),
            "IDR": counts["IDTP"] / max(1, counts["IDTP"] + counts["IDFN"])}


def evaluate_tracking(sequence: dict, predictions: list[list[dict]], iou_threshold: float = 0.5) -> dict:
    """Evaluate exact GT only, with class-aware per-class and micro-aggregated identity metrics; never invent real GT."""
    validate_sequence(sequence)
    if sequence["kind"] == "detections_only":
        raise ValueError("Identity accuracy requires annotated tracking ground truth, not image detections or a slideshow.")
    if len(predictions) != len(sequence["frames"]) or not math.isfinite(iou_threshold) or not 0 < iou_threshold <= 1:
        raise ValueError("Predictions must cover every frame and use a positive IoU threshold <= 1.")
    identities = {}
    for frame in predictions:
        seen = set()
        for item in frame:
            identity, label = item["id"], TARGET_LABELS.get(item["label"])
            box = item["box"]
            if (type(identity) is not int or identity < 1 or identity in seen or label not in ("pedestrian", "forklift")
                    or len(box) != 4 or not np.isfinite(box).all() or box[2] <= box[0] or box[3] <= box[1]
                    or (identity in identities and identities[identity] != label)):
                raise ValueError("Predicted IDs must be class-stable, unique per frame, with finite positive-area boxes.")
            seen.add(identity)
            identities[identity] = label
    classes = {label: score_class(sequence["frames"], predictions, label, iou_threshold)
               for label in ("pedestrian", "forklift")}
    totals = {key: sum(result[key] for result in classes.values())
              for key in next(iter(classes.values())) if key not in ("IDF1", "IDP", "IDR")}
    return {"kind": sequence["kind"], "iou_threshold": iou_threshold, "per_class": classes,
            "overall": finalize_identity(totals), "real_world_tracking_metrics_available": False,
            "definition": "Class-aware IoU matching; CLEAR-style previous-frame continuity for IDSW; fragmentation counts matched/unmatched/matched visible GT runs; sequence-global potential-match assignment for IDF1. No MOTChallenge distractor/ignore-region preprocessing."}
