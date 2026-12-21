# Phase 2B preparation workflow and architectural decisions

Status: the approved Construction-PPE archive has been downloaded, extracted and
audited. See [the audit](dataset-audit-2026-12-20.md) for measured counts and
hardware estimates. **No reviewed two-class dataset is prepared yet. No training
or real-checkpoint accuracy evaluation has run.** All source image origins remain
unknown; the real-only holdout gate is deliberately not bypassed. Phase 1 capture
and Phase 2 inference remain unchanged.

## Commands safe to run now

```powershell
# Print plans only: these do not load models or call train/val
.\.venv\Scripts\python.exe scripts/train_detector.py --model yolo11n
.\.venv\Scripts\python.exe scripts/train_detector.py --model yolo11s
.\.venv\Scripts\python.exe scripts/evaluate_detector.py --weights "models\not-yet-trained.pt"

# Unit tests use tiny generated fixtures; no public dataset or model download
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The training plans explicitly report the prepared dataset as blocked until the
reviewed local files exist. Both model recipes use `configs/fine_tuning.json`;
only pretrained model size and run name differ. Existing local nano/small
weights are used. Missing weights do not trigger automatic downloads.

## Source audit and subsequent curation

1. Obtain only the pinned archive identified in `configs/dataset_preparation.json`.
   Retain its upstream license and metadata; verify its checksum. Extract locally
   to `data/raw/construction-ppe` so `images/train`, `images/val`, and matching
   `labels` directories exist. This approved download/extraction is complete.
   `scripts/audit_dataset.py --extract` provides checksum/CRC/path-checked first
   extraction of an already local archive; omit `--extract` for repeat audits.
   The training, evaluation and two-class preparation scripts never download it.
2. The audit has already generated `outputs/dataset_audit/provenance_review.csv`,
   retaining unknown origin and blank scene groups. Do not mark these reviewed
   automatically. Source labels have 94 tiny boundary-rounding violations and
   need an explicitly curated revision before the strict importer will accept
   them. The existing inventory command also uses that strict importer and will
   refuse the current source; this is expected, not a reason to weaken the gate:

```powershell
.\.venv\Scripts\python.exe scripts/prepare_dataset.py inventory --review outputs/dataset-review.csv
```

3. Review `outputs/dataset-review.audit.json` and every image's target annotations.
   Complete the CSV: `group_id` is a shared camera/video/scene or generation-template
   identity; `origin` is verified `real` or `synthetic`; `reviewed` is `true` only
   after checking annotation completeness. Do not fill arbitrary unique IDs for
   adjacent video frames or mark unknown provenance as real just to pass a gate.
4. Build a new local dataset version:

```powershell
.\.venv\Scripts\python.exe scripts/prepare_dataset.py prepare --review outputs/dataset-review.csv
```

5. Review `data/prepared/factoryshield/manifest.json`, `review.csv`, attribution,
   class counts, origin counts, negative counts, and the grouped partition sizes.
   Inspect the actual boxes and duplicate clusters. Large groups or scarce real
   forklift scenes may make useful holdouts impossible; the script then stops
   instead of leaking groups to manufacture class coverage.

Expected output:

```text
data/prepared/factoryshield/
  data.yaml                 # JSON-compatible YAML, local paths only
  manifest.json             # identities, provenance, groups, distributions
  review.csv
  ATTRIBUTION.txt
  images/{train,val,test}/
  labels/{train,val,test}/
```

The default review CSV is never overwritten. Preparation refuses an existing
output directory; change the recipe's output path for a new version. A failed
write can leave a partial directory, but without a valid manifest it cannot
pass the training preflight.

## Training/evaluation after separate authorization

These commands are documented for later use, **not executed in this increment**:

```powershell
.\.venv\Scripts\python.exe scripts/train_detector.py --model yolo11n --execute
.\.venv\Scripts\python.exe scripts/train_detector.py --model yolo11s --execute

# Compare development metrics on val; use different output names per checkpoint
.\.venv\Scripts\python.exe scripts/evaluate_detector.py --weights outputs/training/yolo11n_seed42/weights/best.pt --split val --device cuda:0 --output outputs/evaluation/nano_val.json --execute

# Use test only after choosing model/hyperparameters with validation
.\.venv\Scripts\python.exe scripts/evaluate_detector.py --weights outputs/training/yolo11n_seed42/weights/best.pt --split test --device cuda:0 --output outputs/evaluation/nano_test.json --execute
```

CPU is supported with `--device cpu`; the training recipe defaults to CUDA 0
and fails if unavailable. No silent hardware fallback occurs. Checkpoints,
plots, and a ForkSight AI experiment record are saved under `outputs/training`.
Evaluation saves JSON, confusion/metric plots from Ultralytics, per-class
precision/recall/AP, and a separate synchronous latency measurement.

## Architectural decisions

1. **Preparation is independent of inference.** New dataset, fine-tuning, and
   evaluation modules do not change `VideoStream`, detector results, or the live
   pipeline. A small artifact-digest helper is shared with the existing benchmark.
2. **Local-only inputs and explicit execution.** No network/download code is in
   these tools. Planning is the default. Training/evaluation require `--execute`,
   audited data, and actual local weights. Foreign YAML download hooks are rejected.
3. **Version and extraction identity.** Pin the source archive hash, size/version
   in documentation, expected image count, and explicit source names in a recipe.
   Every extracted image/label must match a unique archive member byte-for-byte.
   This catches old schemas and a correct ZIP beside the wrong extracted files.
4. **Only two semantic classes.** November `Person` (5) maps to `person` (0);
   `forklift` (10) maps to `forklift` (1). Other PPE boxes are discarded. Cars,
   trucks, pallet trucks, and ambiguous `none` categories are never forklift labels.
5. **Strict labels, including background images.** Require finite, in-bounds,
   positive normalized YOLO boxes and integer source class IDs. Missing labels
   are errors, not assumed negatives. Keep a reviewed target-free image as an
   empty label file. Repeated identical box rows are collapsed in converted labels.
6. **Deduplicate before splitting.** Hash file bytes for provenance and decoded
   pixels to catch metadata/re-encoding variants that preserve pixels. Drop all
   but one pixel-identical image; conflicting target labels stop preparation.
7. **Near duplicates are grouped, not blindly deleted.** A 64-bit DCT perceptual
   hash with Hamming distance <=6 flags candidates. Source groups and candidate
   pairs are joined transitively, including relationships carried by a removed
   exact duplicate. Related samples never split apart. The threshold is a
   conservative heuristic, not proof that all duplicate variants were found.
8. **Provenance is essential.** Human camera/sequence/scene/template grouping
   catches correlated samples that a visual hash misses. Inventory candidates
   must be inspected; false positives can create oversized groups, and crops or
   viewpoint changes can escape detection. No automatic hash proves independence.
9. **Real-only development holdouts.** Split independent real groups approximately
   70/15/15 with seed 42. All generated or mixed-origin components go to training.
   Greedy assignment prioritizes target presence, then image-count balance;
   it does not guarantee exact class or image ratios. Both targets must appear
   in every split. Report the actual distribution; do not pre-augment then split.
10. **Publisher splits are deliberately rebuilt.** The original train/val labels
    are retained as provenance, but all images are grouped together first. This
    is a new ForkSight AI partition and is not comparable to publisher scores.
    Synthetic-heavy training can still introduce a domain gap; no "real accuracy"
    claim follows from the selected source alone.
11. **Immutable prepared versions.** Manifest file/label hashes, source groups,
    perceptual distances, split coverage, and file inventory are checked again
    before training/evaluation. Ordinary Ultralytics label cache files are
    ignored as generated metadata. Unlisted images/labels or changed annotations
    fail. Original human review and attribution travel with the prepared data.
12. **Comparable fine-tuning recipes.** Start from existing pretrained YOLO11n/s
    detection weights. Ultralytics adapts the detection head to two classes.
    Use the same splits, seed 42, 50-epoch cap, batch 8, 640 input, AdamW,
    learning-rate schedule, patience 10, and augmentations. No hyperparameter
    search or resuming an old run silently occurs. Early stopping means actual
    epoch counts may differ; record them with the framework's training outputs.
13. **Conservative augmentation and reproducibility.** Moderate color jitter,
    horizontal flips, and mosaic only during training; no vertical flips,
    rotations, mixup, or copy-paste. FP32/AMP disabled avoids AMP checks and
    makes the initial comparison simpler. Workers=0 supports Windows. Seeds,
    deterministic requests, package versions, recipe/dataset/weight hashes, and
    exact parameters are recorded. Different drivers/GPUs can still vary.
14. **Accuracy evaluation uses labeled held-out images.** Evaluate precision,
    recall, mAP50, mAP50-95, and both classes with matching indices. Use a low
    validation confidence floor (0.001), NMS IoU 0.7, batch 1, rect=False, and FP32.
    Summary precision/recall are Ultralytics' maximum-F1 validation summaries,
    not deployment-threshold guarantees. Absent class metrics are null rather
    than an imputed dataset mean. See the [validation API](https://docs.ultralytics.com/modes/val/).
15. **Latency is separate from accuracy.** After releasing the validation model,
    use the deployment detector on up to 100 deterministically sorted images
    from the same split, confidence 0.5, three warm-up predictions, then
    mean/median/p95 wall-clock latency. Reads/drawing are excluded; preprocessing,
    prediction, postprocessing, and GPU synchronization are included. Deployment
    minimal letterboxing differs from square validation; backend validation
    speed is reported separately. Use the Phase 2 benchmark for full-pipeline FPS.
16. **Test is not a tuning set.** Choose model size, augmentations, and thresholds
    using validation only. Report test once the experiment is fixed. A future
    independently acquired fixed-CCTV test set is still needed for deployment.
17. **No unearned results.** Generated fixtures prove tooling behavior, not
    public annotation quality, class balance, trained accuracy, or training GPU
    compatibility. No model has been fine-tuned in this phase.

## Function guide

Each function has a purpose docstring; the main responsibilities are:

| Function | Purpose |
| --- | --- |
| `dataset.read_config` | Resolve local paths and validate the source recipe. |
| `dataset.read_labels` | Validate source boxes and remap only target classes. |
| `dataset.image_fingerprints` | Produce decoded-pixel and perceptual identities. |
| `dataset.scan_source` | Verify the archive/extraction and inventory annotations. |
| `dataset.near_pairs` | Enumerate candidate visual duplicate relationships. |
| `dataset.write_inventory` | Create untouched human-review templates and counts. |
| `dataset.read_review` | Require complete provenance and reviewed annotations. |
| `ImageGroups.__init__/find/merge` | Maintain transitive relationships between related images. |
| `dataset.group_and_deduplicate` | Remove exact duplicates and connect related samples. |
| `dataset.assign_splits` | Allocate real scene groups without splitting components. |
| `dataset.prepare_dataset` | Copy two-class data and write provenance/distribution artifacts. |
| `dataset.validate_prepared` | Check dataset integrity and leakage boundaries before experiments. |
| `fine_tuning.environment_details` | Record reproducibility-relevant package/runtime versions. |
| `fine_tuning.configure_runtime` | Seed libraries and request deterministic execution. |
| `fine_tuning.build_training_plan` | Construct comparable recipes without loading models. |
| `fine_tuning.execute_training` | Explicitly run only a valid, unblocked local plan. |
| `evaluation.summarize_accuracy` | Extract aggregate and per-class validation metrics. |
| `evaluation.measure_latency` | Measure warm-up-excluded batch-one prediction latency. |
| `evaluation.execute_evaluation` | Validate a checkpoint and save an auditable report. |
| Module `main` functions | Parse options, enforce execution gates, and report errors. |

## Verification performed

The tests build tiny random PNG images and local ZIP fixtures, use artificial
review metadata, and mock model results. They check mapping, duplicate conflicts,
source/provenance grouping, deterministic partitions, real-only holdouts,
archive/extraction integrity, missing/invalid labels, tampering/download-hook
rejection, plan-only defaults, missing-class metrics, and latency warm-up
exclusion. No dataset download, real model training, or accuracy claim is part
of these tests.

Verification result: **65 tests passed** across the project. Both fine-tuning
CLI defaults reported `training_started: false` and a blocked, missing prepared
dataset. The evaluation CLI default reported `evaluation_started: false`.
Train/validation framework calls were tested only through mocks.
