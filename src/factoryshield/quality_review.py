"""Prepare read-only quality-review evidence, never corrected source data or model training."""

import argparse
from collections import Counter
import csv
from decimal import Decimal
import html
import json
import math
from pathlib import Path
import random

import cv2
import numpy as np

from factoryshield.artifacts import file_sha256
from factoryshield.dataset import read_config
from factoryshield.dataset_audit import render_annotated, verify_extracted_archive


def clipping_proposal(line: str) -> dict:
    """Calculate a decimal-exact border-clipping proposal without applying any annotation edit."""
    values = line.split()
    if len(values) != 5:
        raise ValueError("A proposed detection annotation needs five fields.")
    class_id, center_x, center_y, width, height = map(Decimal, values)
    if (not all(value.is_finite() for value in (class_id, center_x, center_y, width, height))
            or class_id != int(class_id) or class_id < 0 or width <= 0 or height <= 0):
        raise ValueError("Cannot propose clipping for an invalid class or box.")
    edges = (center_x - width / 2, center_y - height / 2,
             center_x + width / 2, center_y + height / 2)
    clipped = [min(Decimal(1), max(Decimal(0), edge)) for edge in edges]
    left, top, right, bottom = clipped
    if right <= left or bottom <= top:
        raise ValueError("Clipping would erase the box.")
    proposal = [str(int(class_id))] + [f"{value:.8f}" for value in
                ((left + right) / 2, (top + bottom) / 2, right - left, bottom - top)]
    excursion = max(abs(edge - bound) for edge, bound in zip(edges, clipped))
    return {"original": line, "proposed": " ".join(proposal),
            "maximum_edge_change": float(excursion), "applied": False,
            "numerical_classification": "rounding_scale" if excursion <= Decimal("0.00001") else "needs_investigation"}


def forklift_features(record: dict, frame: np.ndarray) -> list[dict]:
    """Measure clipped box size/luma and person-box overlap, not physical distance or true occlusion."""
    height, width = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    boxes = record["annotation"]["preview_boxes"]
    people = [box["xyxy"] for box in boxes if box["class"] == "person"]
    features = []
    for box in boxes:
        if box["class"] != "forklift":
            continue
        left, top, right, bottom = box["xyxy"]
        left, right = np.clip([left, right], 0, width)
        top, bottom = np.clip([top, bottom], 0, height)
        area = (right - left) * (bottom - top)
        if area <= 0:
            raise ValueError("A forklift annotation has no in-image area.")
        size = math.sqrt(area) * 640 / max(width, height)
        overlaps = [max(0, min(right, person[2]) - max(left, person[0]))
                    * max(0, min(bottom, person[3]) - max(top, person[1])) / area for person in people]
        crop = gray[math.floor(top):math.ceil(bottom), math.floor(left):math.ceil(right)]
        features.append({"index": record["index"], "image": record["image"], "split": record["split"],
                         "annotation_line": box["line"], "area_fraction": float(area / (width * height)),
                         "sqrt_area_at_640": float(size),
                         "size_bin_640": "small" if size < 32 else "medium" if size < 96 else "large",
                         "min_side_at_640": float(min(right - left, bottom - top) * 640 / max(width, height)),
                         "mean_box_luma": float(crop.mean()),
                         "person_overlap_fraction_max": float(max(overlaps, default=0)),
                         "touches_image_border": bool(min(left, top, width - right, height - bottom) <= 0.02),
                         "camera_angle": "unreviewed", "occlusion": "unreviewed", "origin": "unknown"})
    return features


def select_strata(records: list[dict], features: list[dict], seed: int) -> dict:
    """Select reproducible diagnostic cohorts, retaining every forklift-only and neither-target image."""
    generator = random.Random(seed)
    reasons = {}

    def add(indices: list[int], reason: str, limit: int | None = None) -> None:
        """Add a seeded subset of one cohort without losing an image's other selection reasons."""
        candidates = sorted(set(indices))
        selected = candidates if limit is None else generator.sample(candidates, min(limit, len(candidates)))
        for index in selected:
            reasons.setdefault(index, []).append(reason)

    people_only = []
    for record in records:
        counts = record["annotation"]["class_counts"]
        person, forklift = counts.get("person", 0), counts.get("forklift", 0)
        if not person and not forklift:
            add([record["index"]], "neither_target")
        elif forklift and not person:
            add([record["index"]], "forklift_only")
        elif person and not forklift:
            people_only.append(record["index"])
    add(people_only, "person_only_control", 6)
    for split in ("train", "val"):
        subset = [feature for feature in features if feature["split"] == split]
        for size in ("small", "medium", "large"):
            add([feature["index"] for feature in subset if feature["size_bin_640"] == size],
                f"{split}_{size}_forklift", 3)
        ordered = sorted(subset, key=lambda feature: (feature["mean_box_luma"], feature["index"]))
        add([feature["index"] for feature in ordered[:10]], f"{split}_low_luma_proxy", 3)
        add([feature["index"] for feature in ordered[-10:]], f"{split}_high_luma_proxy", 3)
    add([feature["index"] for feature in features if feature["person_overlap_fraction_max"] >= 0.1],
        "person_overlap_proxy", 6)
    return {"seed": seed, "indices": sorted(reasons),
            "reasons": {str(index): value for index, value in sorted(reasons.items())}}


def save_grid(images: list[np.ndarray], captions: list[str], path: Path, columns: int = 4) -> None:
    """Write a labeled grid with enough resolution for initial annotation screening."""
    cell_width, cell_height = 480, 400
    canvas = np.full((math.ceil(len(images) / columns) * cell_height, columns * cell_width, 3), 240, np.uint8)
    for index, (frame, caption) in enumerate(zip(images, captions)):
        scale = min(cell_width / frame.shape[1], (cell_height - 38) / frame.shape[0])
        frame = cv2.resize(frame, (round(frame.shape[1] * scale), round(frame.shape[0] * scale)))
        left, top = index % columns * cell_width, index // columns * cell_height
        cv2.putText(canvas, caption, (left + 5, top + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.43,
                    (0, 0, 0), 1, cv2.LINE_AA)
        canvas[top + 38:top + 38 + frame.shape[0], left:left + frame.shape[1]] = frame
    if not cv2.imwrite(str(path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 94]):
        raise OSError(f"Cannot write {path}")


def flag_crop(root: Path, record: dict, flag: dict) -> np.ndarray:
    """Magnify the original flagged box with limited context and no automatic source correction."""
    frame = cv2.imread(str(root / record["image"]))
    values = list(map(float, flag["text"].split()))
    _, center_x, center_y, width, height = values
    image_height, image_width = frame.shape[:2]
    left, right = (center_x - width / 2) * image_width, (center_x + width / 2) * image_width
    top, bottom = (center_y - height / 2) * image_height, (center_y + height / 2) * image_height
    cv2.rectangle(frame, (round(left), round(top)), (round(right), round(bottom)), (0, 180, 255), 3)
    margin = max(12, round(max(right - left, bottom - top) * 0.08))
    return frame[max(0, math.floor(top) - margin):min(image_height, math.ceil(bottom) + margin),
                 max(0, math.floor(left) - margin):min(image_width, math.ceil(right) + margin)]


def prepare_review(config: dict, audit_directory: Path, output: Path) -> dict:
    """Verify the immutable source and write new proposals, measurements and review previews only."""
    if output.exists():
        raise FileExistsError("Review output exists; choose a new directory to preserve human work.")
    if file_sha256(config["archive"]) != config["archive_sha256"]:
        raise ValueError("Archive identity changed.")
    integrity = verify_extracted_archive(config)
    if integrity["crc_error"] or integrity["mismatches"]:
        raise ValueError("Extracted source differs from the archive.")
    audit = json.loads((audit_directory / "audit.json").read_text(encoding="utf-8"))
    records = json.loads((audit_directory / "image_records.json").read_text(encoding="utf-8"))
    if audit["archive_sha256"] != config["archive_sha256"] or len(records) != config["expected_images"]:
        raise ValueError("Audit identity or image inventory changed.")
    by_path = {record["image"]: record for record in records}
    output.mkdir(parents=True)
    previews = output / "previews"
    previews.mkdir()
    flags = []
    for index, flag in enumerate(audit["annotation_errors"], 1):
        record = by_path[flag["image"]]
        label_path = config["root"] / flag["image"].replace("images/", "labels/", 1)
        label_path = label_path.with_suffix(".txt")
        if label_path.read_text(encoding="utf-8").splitlines()[flag["line"] - 1] != flag["text"]:
            raise ValueError("Audited annotation text changed.")
        flags.append({"flag_id": index, "index": record["index"], "image": record["image"],
                      "line": flag["line"], "source_label_sha256": file_sha256(label_path),
                      "class": config["source_names"][int(flag["text"].split()[0])].casefold(),
                      **clipping_proposal(flag["text"]), "visual_status": "pending"})
    for offset in range(0, len(flags), 12):
        subset = flags[offset:offset + 12]
        images = [flag_crop(config["root"], by_path[flag["image"]],
                            {"text": flag["original"]}) for flag in subset]
        captions = [f"F{flag['flag_id']:03d} img#{flag['index']:04d} line{flag['line']} {flag['class']}"
                    for flag in subset]
        save_grid(images, captions, previews / f"flags_{offset // 12 + 1:02d}.jpg")
    features = []
    for record in records:
        if record["annotation"]["class_counts"].get("forklift", 0):
            frame = cv2.imread(str(config["root"] / record["image"]))
            if frame is None or file_sha256(config["root"] / record["image"]) != record["sha256"]:
                raise ValueError("A forklift source image changed or failed decoding.")
            features.extend(forklift_features(record, frame))
    selection = select_strata(records, features, 42)
    selected = [record for record in records if record["index"] in selection["indices"]]
    for offset in range(0, len(selected), 8):
        subset = selected[offset:offset + 8]
        save_grid([render_annotated(config["root"], record) for record in subset],
                  [f"img#{record['index']:04d} {record['split']} | origin UNKNOWN" for record in subset],
                  previews / f"strata_{offset // 8 + 1:02d}.jpg", 2)
    for record in selected:
        cv2.imwrite(str(previews / f"image_{record['index']:04d}.jpg"), render_annotated(config["root"], record, 1920))
    for name, rows in (("flags", flags), ("forklift_features", features)):
        (output / f"{name}.json").write_text(json.dumps(rows, indent=2, allow_nan=False), encoding="utf-8")
        if rows:
            with (output / f"{name}.csv").open("w", newline="", encoding="utf-8") as target:
                writer = csv.DictWriter(target, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    (output / "strata.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    summary = {"training_started": False, "source_modified": False, "source_integrity": integrity,
               "audit_sha256": file_sha256(audit_directory / "audit.json"),
               "records_sha256": file_sha256(audit_directory / "image_records.json"),
               "source_archive_sha256": config["archive_sha256"],
               "flag_count": len(flags), "flag_images": len({flag["image"] for flag in flags}),
               "numerical_classes": dict(Counter(flag["numerical_classification"] for flag in flags)),
               "forklift_boxes": len(features), "size_bins_at_640": dict(Counter(feature["size_bin_640"] for feature in features)),
               "size_bins_by_split": {split: dict(Counter(feature["size_bin_640"] for feature in features if feature["split"] == split))
                                      for split in ("train", "val")},
               "person_overlap_proxy_at_least_10_percent": sum(feature["person_overlap_fraction_max"] >= 0.1 for feature in features),
               "border_touch_boxes": sum(feature["touches_image_border"] for feature in features),
               "forklift_luma_percentiles": np.percentile([feature["mean_box_luma"] for feature in features], [0, 10, 50, 90, 100]).tolist(),
               "manual_selected_images": len(selected), "manual_review_status": "pending",
               "origin_status": "All unknown; these measurements establish neither real provenance nor test independence."}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    links = "".join(f'<li><a href="image_{record["index"]:04d}.jpg">#{record["index"]:04d} '
                    f'{html.escape(record["image"])}</a></li>' for record in selected)
    (previews / "index.html").write_text('<!doctype html><meta charset="utf-8"><h1>Quality review</h1>'
        '<p>Ultralytics Construction-PPE, November 2026, CC BY 4.0. Changes: annotation overlays, '
        'resizing and crops. All origins UNKNOWN. Numeric clipping proposals are NOT applied. '
        'Review flags_01 through flags_08 and strata grids; record findings separately.</p><ul>' + links + '</ul>', encoding="utf-8")
    return summary


def record_review_status(output: Path, review_path: Path) -> dict:
    """Bind an explicit visual-review log to generated evidence without certifying expert quality or origin."""
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    review = json.loads(review_path.read_text(encoding="utf-8"))
    for key in ("source_archive_sha256", "audit_sha256", "records_sha256"):
        if review[key] != summary[key]:
            raise ValueError("Review log refers to different audit/source evidence.")
    flags = json.loads((output / "flags.json").read_text(encoding="utf-8"))
    selected = json.loads((output / "strata.json").read_text(encoding="utf-8"))["indices"]
    reviewed = {number for first, last in review["flag_review"]["reviewed_flag_id_ranges_inclusive"]
                for number in range(first, last + 1)}
    if (reviewed != {flag["flag_id"] for flag in flags}
            or set(selected) != set(review["stratified_review"]["reviewed_indices"])):
        raise ValueError("Visual-review coverage must exactly match all flags and selected images.")
    if (output / "review_status.json").exists() or (output / "reviewed_flags.csv").exists():
        raise FileExistsError("Recorded visual review already exists; use a new evidence version.")
    for flag in flags:
        flag["visual_status"] = "assistant_crop_screened_expert_signoff_pending"
    with (output / "reviewed_flags.csv").open("x", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=list(flags[0]))
        writer.writeheader()
        writer.writerows(flags)
    status = {"review_log_sha256": file_sha256(review_path), "reviewer": review["reviewer"],
              "flags_visually_screened": len(reviewed), "stratified_images_screened": len(selected),
              "expert_signoff": review["expert_signoff"], "semantic_quality_approved": False,
              "source_modified": False, "all_local_origins": "unknown", "training_started": False}
    (output / "review_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    return status


def main(argv: list[str] | None = None) -> int:
    """Generate read-only quality-review artifacts from the already approved local archive."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/dataset_preparation.json"))
    parser.add_argument("--audit", type=Path, default=Path("outputs/dataset_audit"))
    parser.add_argument("--output", type=Path, default=Path("outputs/quality_review"))
    parser.add_argument("--review-log", type=Path, help="record an explicit completed visual log against existing evidence")
    args = parser.parse_args(argv)
    report = (record_review_status(args.output, args.review_log) if args.review_log else
              prepare_review(read_config(args.config), args.audit, args.output))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
