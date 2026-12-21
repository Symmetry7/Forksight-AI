"""Bounded, cache-based threshold diagnostics; no training or changes to runtime defaults."""

from dataclasses import asdict
import hashlib
import json
import math

import numpy as np

from factoryshield.detection import TARGET_LABELS
from factoryshield.tracking import TRACKER_NAMES, TrackerConfig
from factoryshield.tracking_benchmark import replay_sequence
from factoryshield.tracking_evaluation import maximum_assignment, overlap_matrix, validate_sequence


DETECTOR_FLOORS = (0.1, 0.2, 0.3, 0.5)
TRACKER_PROFILES = {
    "baseline": TrackerConfig(),
    "moderate": TrackerConfig(high_confidence=0.3, new_track_confidence=0.35),
    "relaxed": TrackerConfig(high_confidence=0.15, new_track_confidence=0.2),
}
LABELS = ("pedestrian", "forklift")


def validate_cache_pair(reference: dict, candidate: dict) -> None:
    """Reject cross-resolution comparisons with different sources, weights, frame alignment or annotations."""
    for sequence in (reference, candidate):
        validate_sequence(sequence)
    keys = ("kind", "fps", "width", "height", "source_video_sha256", "source_gt_sha256", "weights_sha256")
    if (any(reference[key] != candidate[key] for key in keys)
            or reference["detector"]["confidence"] != candidate["detector"]["confidence"]
            or len(reference["frames"]) != len(candidate["frames"])):
        raise ValueError("Resolution caches must share input provenance, floor, dimensions and frame count.")
    for original, compared in zip(reference["frames"], candidate["frames"]):
        if any(original[key] != compared[key] for key in ("frame", "source_frame", "timestamp_s", "ground_truth")):
            raise ValueError("Resolution caches have different source frames, timestamps or GT.")


def filtered_sequence(sequence: dict, confidence: float) -> dict:
    """Filter post-NMS cached detections without mutating inputs or pretending to recover censored scores."""
    validate_sequence(sequence)
    if (not math.isfinite(confidence) or not sequence["detector"]["confidence"] <= confidence <= 1):
        raise ValueError("Threshold must be at least the cache's detector floor and at most one.")
    return {**sequence, "frames": [
        {**frame, "detections": [item for item in frame["detections"] if item["confidence"] >= confidence]}
        for frame in sequence["frames"]]}


def spatial_matches(truth: list[dict], predictions: list[dict]) -> list[tuple[int, int]]:
    """Match boxes at class-aware IoU >= 0.5, maximizing match count before IoU, without using identities."""
    similarities = overlap_matrix(truth, predictions)
    valid = similarities >= 0.5
    scores = np.where(valid, 1 + min(similarities.shape, default=0) + similarities, 0)
    return [(target, prediction) for target, prediction in maximum_assignment(scores) if valid[target, prediction]]


def precision_recall(counts: dict) -> dict:
    """Add frame-level precision, recall and F1, keeping absent precision/recall explicitly undefined."""
    true_positive = counts["true_positives"]
    predicted = true_positive + counts["false_positives"]
    support = true_positive + counts["false_negatives"]
    return {**counts, "precision": true_positive / predicted if predicted else None,
            "recall": true_positive / support if support else None,
            "F1": 2 * true_positive / (predicted + support) if predicted + support else None}


def detector_metrics(sequence: dict) -> dict:
    """Count all detector boxes, duplicates and misses independently of tracker birth/identity decisions."""
    validate_sequence(sequence)
    if sequence["kind"] == "detections_only":
        raise ValueError("Detection accuracy requires explicit ground truth in every frame.")
    classes = {}
    for label in LABELS:
        counts = dict(true_positives=0, false_positives=0, false_negatives=0)
        for frame in sequence["frames"]:
            targets = [item for item in frame["ground_truth"] if TARGET_LABELS[item["label"]] == label]
            predictions = [item for item in frame["detections"] if TARGET_LABELS[item["label"]] == label]
            matched = len(spatial_matches(targets, predictions))
            counts["true_positives"] += matched
            counts["false_positives"] += len(predictions) - matched
            counts["false_negatives"] += len(targets) - matched
        classes[label] = precision_recall(counts)
    totals = {key: sum(item[key] for item in classes.values())
              for key in ("true_positives", "false_positives", "false_negatives")}
    return {"per_class": classes, "overall": precision_recall(totals), "iou_threshold": 0.5}


def distribution(values: list[float]) -> dict:
    """Summarize a finite empirical distribution, returning null quantiles rather than inventing empty samples."""
    return {"count": len(values), "quantiles":
            dict(zip(("min", "p10", "median", "p90", "max"),
                     [float(value) for value in np.percentile(values, [0, 10, 50, 90, 100])])) if values else None}


def forklift_diagnostics(sequence: dict) -> dict:
    """Describe score censoring, TP/FP scores and visible forklift geometry without excluding difficult targets."""
    validate_sequence(sequence)
    scores, true_scores, false_scores = [], [], []
    widths, heights, areas, identities = [], [], [], set()
    size_support, size_hits = [0, 0, 0], [0, 0, 0]
    scale = sequence["detector"]["image_size"] / max(sequence["width"], sequence["height"])
    short_sides = []
    for frame in sequence["frames"]:
        targets = [item for item in frame["ground_truth"] if item["label"] == "forklift"]
        predictions = [item for item in frame["detections"] if item["label"] == "forklift"]
        matched = spatial_matches(targets, predictions)
        matched_truth, matched_predictions = {pair[0] for pair in matched}, {pair[1] for pair in matched}
        for index, target in enumerate(targets):
            width, height = target["box"][2] - target["box"][0], target["box"][3] - target["box"][1]
            widths.append(width)
            heights.append(height)
            areas.append(width * height)
            identities.add(target["id"])
            short_sides.append(min(width, height) * scale)
            size_bin = 0 if math.sqrt(width * height) * scale < 32 else (1 if math.sqrt(width * height) * scale < 96 else 2)
            size_support[size_bin] += 1
            size_hits[size_bin] += int(index in matched_truth)
        for index, item in enumerate(predictions):
            scores.append(item["confidence"])
            (true_scores if index in matched_predictions else false_scores).append(item["confidence"])
    edges = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 1.0]
    return {"confidence": distribution(scores), "matched_confidence": distribution(true_scores),
            "unmatched_confidence": distribution(false_scores), "histogram_edges": edges,
            "histogram_counts": np.histogram(scores, bins=edges)[0].tolist(),
            "score_censoring_floor": sequence["detector"]["confidence"],
            "gt_visible_width_px": distribution(widths), "gt_visible_height_px": distribution(heights),
            "gt_visible_area_px2": distribution(areas), "gt_identities": len(identities),
            "projected_short_side_px": distribution(short_sides),
            "projected_short_side_below_one_px": sum(value < 1 for value in short_sides),
            "size_bins_projected_sqrt_area_px": ["<32", "32..95.999", ">=96"],
            "size_bin_support": size_support, "size_bin_true_positives": size_hits,
            "note": "Visible boxes, not amodal extent. Scale is nominal long-side resize, before stride padding. Every positive-area GT retained; IoU >= .5; repeated frames are correlated."}


def evaluate_configuration(sequence: dict, tracker: str, profile: str, confidence: float) -> dict:
    """Score a frozen detector floor/tracker profile using identical cached candidate boxes."""
    filtered = filtered_sequence(sequence, confidence)
    replay = replay_sequence(filtered, tracker, TRACKER_PROFILES[profile])
    accuracy = replay["accuracy"]
    for result in [accuracy["overall"], *accuracy["per_class"].values()]:
        result.update(precision_recall(result))
    return {"tracker": tracker, "profile": profile, "detector_confidence": confidence,
            "tracker_configuration": asdict(TRACKER_PROFILES[profile]),
            "detector": detector_metrics(filtered), "tracking": accuracy}


def calibration_sweep(sequence: dict) -> list[dict]:
    """Evaluate exactly 24 predeclared combinations per resolution; never accept evaluation data for selection."""
    return [evaluate_configuration(sequence, tracker, profile, confidence)
            for confidence in DETECTOR_FLOORS for profile in TRACKER_PROFILES for tracker in TRACKER_NAMES]


def selection_key(row: dict) -> tuple:
    """Rank calibration tracked macro-F1, then IDF1, fewer false positives and deterministic conservative ties."""
    classes = row["tracking"]["per_class"]
    macro_f1 = sum(classes[label]["F1"] or 0 for label in LABELS) / len(LABELS)
    overall = row["tracking"]["overall"]
    return (macro_f1, overall["IDF1"] or 0, -overall["false_positives"],
            row["tracker"] == "bytetrack", row["detector_confidence"],
            row["tracker_configuration"]["new_track_confidence"])


def select_configuration(rows: list[dict]) -> dict:
    """Freeze one calibration-only candidate; equally weight the two classes rather than person box counts."""
    if not rows:
        raise ValueError("Calibration rows must not be empty.")
    return max(rows, key=selection_key)


def cached_digest(sequence: dict, confidence: float, frames: int) -> str:
    """Hash canonical detection inputs for linking fresh timed inference to the exact accuracy cache prefix."""
    filtered = filtered_sequence(sequence, confidence)
    digest = hashlib.sha256()
    for frame in filtered["frames"][:frames]:
        digest.update(json.dumps(frame["detections"], sort_keys=True, separators=(",", ":")).encode() + b"\n")
    return digest.hexdigest()
