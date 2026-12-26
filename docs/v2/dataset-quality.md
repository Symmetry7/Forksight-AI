# Dataset quality, taxonomy and review

## Expanded taxonomy and acquired-data gates — 26 December 2026

Preparation and verification accept explicitly declared supported industrial class subsets including `person`; exhaustive_classes must match the selected list. Unknown labels, generic truck-to-forklift mappings, incomplete review and unverified source groups remain rejected/quarantined. A class being configurable is not evidence of sufficient training support: domain experts must approve counts, omissions and semantics before execution. No expanded corpus was certified in this pass.

The preserved LOCO archive adds 5,593 authentic logistics images, but its pinned COCO covers only 5,097 and omits the person class. Its 151,428 boxes pass structural bounds/reference checks, not completeness review. The 496 images absent from annotations stay unlabeled, not negative. `small_load_carrier` and `stillage` require explicit semantic mapping rather than automatic assignment to physical mass/load categories. Preserve five capture subsets and review facility/sequence correlation before partitioning. Inventory, hash receipts and unique image-ID/path mapping are local under `data/raw/loco-v1/`.

Real NVIDIA 026 demonstration sources remain outside training and do not have available evaluation GT. Existing annotation proposal/CVAT workflows still require per-frame human adjudication; no model output became ground truth. Higher resolution, targeted sampling, class balancing and hard negatives are experiments to measure after review, not achieved accuracy improvements.

Implemented `research_dataset.py`, `research_annotations.py`, the V2 inventory,
preparation, annotation-import and review-gallery commands. Raw sources are read
only. Prepared outputs require new directories. Fixtures cover conversions,
corruption gates, grouping, interpolation, label integrity and missing review.

The inventory verified all **996 baseline image/label hashes** and counted
**2,428 person / 337 forklift** annotations. Prior original-source totals remain
2,443/348. No correction was newly claimed. There are **zero exhaustively
human-verified V2 images**, so the admission report correctly reports
`training_ready=false`; it is an audit, not a usable empty training dataset.

## Annotation conventions

`configs/v2_taxonomy.json` is authoritative for the proposed corpus. Canonical
classes are person=0, forklift=1. Counterbalance and rigid-mast reach trucks are
included; telehandlers, walk-behind stackers, pallet trucks and unrelated machinery
remain excluded until separately reviewed. Fuel/power type is metadata, not a new
class. Preserve manufacturers, colors, payload state and worker role diversity.

Forklift boxes cover visible body, guard, mast and visible forks; exclude carried
loads and the separately annotated operator. Record truncation/occlusion. Use
visible rather than invented amodal extent. Tiny or ambiguous objects require
expert resolution; do not remove an uncertain label and keep its pixels as clean
background. A forklift-only source with missing people is quarantined until every
visible person is labeled. No unverified ignore-label strategy is implemented.

Seated operators remain person detection targets, with `role=seated_operator` in
evaluation metadata. That role must not be inferred merely from overlapping boxes.
The production two-class detector has no verified operator-role classifier.

## Conversion and split contract

Each image record supplies source names, an explicit name mapping, format,
annotation path, source/license ID, provenance, group keys, reviewer and exhaustive
class coverage. COCO uses category names and XYWH; VOC uses one-based inclusive
coordinates; YOLO uses the declared source-name order. Unknown mappings, corrupt
images, invalid boxes, crowd/ignore labels and incomplete reviews are rejected or
quarantined. Exact duplicate conflicts halt preparation. Perceptual neighbors are
grouped, not automatically deleted; similar appearance is not proof of duplication.

Use global group keys such as `facility:...`, `camera:...`, `session:...` and
`video:...`. Shared keys and near duplicates are unioned transitively. Related
variants cannot cross splits. Existing eight synthetic scenarios remain eight
groups, not 24. Both real te10/te11 clips share their scene and facility group.
The current corpus's unknown source groups are conservatively one unresolved
component until reviewed; no fabricated camera IDs.

Locked train/val/test requests must agree within each component. Unassigned
development components use approximately 85/15 train/val. Test allocation is
**explicit**, requiring unseen-source attestation; an automatic random 15% would
falsely imply independence. For adequate unseen groups, predeclare approximately
70/15/15 in the reviewed manifest. Group cardinality overrides exact percentages.
Both target classes must exist in train and validation before `training_ready`.

Outputs: dataset.yaml, dataset_manifest.json, class_distribution.csv,
annotation_report.json, duplicate_report.json, source_license_manifest.json,
dataset_preview.html and split_integrity_report.md. Hashes version all copied
images/labels; the manifest digest identifies the dataset version.

## Coverage matrix

The taxonomy enumerates type, color, view, environment, lighting/degradation,
worker and negative categories. `coverage_report.json` currently marks every
category **not exhaustively reviewed**, with zero verified counts. This is missing
review evidence, not a claim that every category is visually absent. Tags must be
assigned through review before any slice performance or diversity claim.

## Existing footage annotation workflow

Prepared **16 CVAT video tasks, 2,658 frame-review entries and 48 spaced preview
frames**. Local gallery: `outputs/v2/failure_analysis/development-review/index.html`.
Click previews for actual scores and tracker state. Selection is early/middle/late,
not 48 verified hard negatives; detection mistakes still need classification.
Priority 1 is 0_te10/0_te11. All source data remain development/regression data.

Use a local CVAT Community instance or an already authorized instance. CVAT's
[video XML format](https://docs.cvat.ai/docs/dataset_management/formats/format-cvat/)
supports editable boxes, track IDs, keyframes, outside and occluded states. No
CVAT service was installed or private footage uploaded by this work.

1. Create a video task from the original clip. Labels: person/forklift; mutable
   role attribute: unknown/walking_or_standing/seated_operator. Import
   `unverified-predictions.xml` as proposals only.
2. Add missed objects, adjust boxes, delete false positives, merge/split identity
   errors. Set outside keyframes at disappearance. Inspect interpolated frames;
   interpolation does not verify a trajectory. Label complete continuous clips
   for tracking; selected exhaustive frames suffice only for detection.
3. Export CVAT video XML. In a copy of review-template.json, bind its SHA-256 and
   the task SHA-256, add the human reviewer's identity and mark only inspected
   frames `verified=true`, `exhaustive_classes=["person","forklift"]`. Explicitly
   verify empty frames too. Do not mechanically mark all predictions reviewed.
4. Import with the command below. It exports YOLO, MOT-compatible gt.txt and role/
   visibility JSON. Sparse coverage is explicitly not complete tracking GT.
   Default visibility from the binary occlusion flag is labeled a proxy.

```powershell
.\.venv\Scripts\python.exe scripts/inventory_v2_dataset.py --output outputs/v2/dataset_audit/new-inventory
.\.venv\Scripts\python.exe scripts/prepare_v2_dataset.py --manifest REVIEWED_MANIFEST.json --output data/prepared/forksight-v2-001
.\.venv\Scripts\python.exe scripts/import_v2_annotations.py --task TASK.json --xml CORRECTED.xml --review VERIFIED_REVIEW.json --output outputs/v2/evaluation/verified-clip
```

No source group or false-positive label has been invented. Actual hard-negative
training, balanced sampling and independent real evaluation await these reviews.
