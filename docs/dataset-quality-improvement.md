# Phase 2D: dataset quality improvement

Status, **2026-12-20**: review tooling, explicit findings, evaluation acquisition
plan and a gated YOLO11n Colab notebook are prepared. **No source annotation or
image was changed. No additional dataset/footage download or training ran.**
Phase 1 capture, Phase 2 inference, original recipes and strict provenance gates
remain unchanged.

## What was actually reviewed

1. All **94 flagged annotation rows**, affecting 87 images, were checked with
   decimal arithmetic and inspected as localized annotated crops on eight grids.
2. **46 seeded stratified full-image previews** (33 train / 13 validation) were
   visually screened across six sheets. Selection covers small/medium/large
   forklifts by split, low/high box-luma extremes, person-overlap candidates,
   person-only controls, **all eight forklift-only images**, and the one
   neither-target image. Eight images received individual higher-resolution
   follow-up; additional diagnostic crops were inspected.
3. `reviews/phase2d_visual_review.json` binds coverage/findings to the archive,
   audit and per-image inventory hashes. `reviews/phase2d_scene_observations.csv`
   records image-specific view/visibility/lighting appearances for the 46 cases.

This is **assistant visual inspection**, not independent expert-human signoff or
an exhaustive semantic audit of every object in all 1,000 images. Numeric checks
are complete; missing-object identity and annotation policy remain explicitly
uncertain where noted. No fabricated corrected ground truth is supplied.

## 1. Decisions on all 94 flags

Every flagged row overshoots an image edge by exactly **0.000005** normalized
units in decimal arithmetic. At 2,048 pixels this is only 0.01024 pixel. These
are export-rounding defects, not meaningful evidence of incorrect object
locations. Counts: 60 person, 11 forklift and 23 PPE rows; 77 train and 17
validation rows. Some images contain several flags.

The proposal retains the source class and clips normalized edges to [0,1],
reconstructing center/width/height with eight decimal places. Example:

```text
Original: 5 0.402330 0.574780 0.288170 0.850450
Proposed: 5 0.40233000 0.57477750 0.28817000 0.85044500
```

All 94 row-level original/proposed strings, line numbers and source-label hashes
are in `outputs/quality_review/flags.csv`; completed crop-screen status is in
`outputs/quality_review/reviewed_flags.csv`. **No proposal is applied.** Raw
source IDs remain unchanged; conversion to two-class 0/1 is a separate future
curation step. The current strict importer still refuses the original rounding
violations. Its tolerance was not weakened.

A localized crop does not establish full-scene completeness. Small PPE crops,
border-touching people and truncated machinery do not justify auto-deletion.
Keep uncertain cases for expert review, with source hashes and reversible edit
records in a new derivative version, never in `data/raw/construction-ppe`.

## 2. Semantic findings: candidates, not invented corrections

| Finding | Evidence and decision |
| --- | --- |
| **Q001, image #819** | Unboxed mast-like industrial vehicle behind the center-left pallet of pipes; the existing forklift box refers to another vehicle at the loading door. **Possible missing forklift**, identity partly occluded; quarantine pending expert confirmation rather than add a guessed box. |
| **Q002, image #837** | Small unboxed vehicle in the overexposed exterior doorway. Forklift versus powered pallet truck is unresolved. **Possible missing vehicle**, not a confirmed forklift omission. |
| **Q003, image #97, line 22** | A construction telehandler with a fork attachment is labeled forklift. Resolve scope before using it for a narrow warehouse-mast-forklift class; do not silently relabel it or hide a visible target as background. |
| **Q004, image #624** | Nested forklift boxes initially looked duplicated. Zoom shows a second partly occluded vehicle; **no duplicate is established**. Preserve rather than delete based on IoU/containment alone. |
| **Q005, image #905, line 10** | At grid scale a forklift box looks like it labels a person. Zoom reveals the forklift behind her. This needs a consistent visible-extent/amodal policy, not automatic false-positive removal. |
| **Q006, image #153** | Hanging helmet/vest, no established person. Retain as a PPE-prop hard negative, but it is an outdoor construction scene, **not an empty warehouse**. |
| **Q007, eight forklift-only images** | Similar worn orange/gray vehicle assets appear across backgrounds. Treat as a conservative related-asset candidate group until provenance is resolved; this is not proof of generated origin or exact duplication. |

Full source paths, line references and candidate pixel regions are in the review
log. Two missing-object **candidates** and one taxonomy issue are identified;
**zero new semantic box edits are independently confirmed/applied**. This is not
a claim of zero missing or incorrect boxes in the corpus. Expert adjudication
is required before final ground truth, particularly on validation cases.

Proposed annotation policy: annotate every identifiable person, including visible
operators; define conventional mast/reach forklifts explicitly; agree telehandler
and pallet-truck exclusions; include attached forks, not loads or detached spares;
choose visible-extent versus amodal boxes consistently; define how reflections,
tiny ambiguous silhouettes and fully occluded objects are handled. Exclude
unresolved images from scored sets instead of using incomplete negative labels.

## 3. Forklift size, visibility, view and lighting

All **348 raw forklift boxes** are measured, including boundary-rounding rows.
Edges are clipped **for measurement only**, without changing labels. Size is
`sqrt(box area) × 640 / max(image width, image height)`, matching a square
640-pixel letterbox. Bins are diagnostic conventions, not COCO's native-pixel bins.

| Forklift size at 640 | Train | Validation | Total | Share |
| --- | ---: | ---: | ---: | ---: |
| Small, sqrt-area <32 px | 12 | 3 | 15 | 4.31% |
| Medium, 32–<96 px | 61 | 18 | 79 | 22.70% |
| Large, >=96 px | 202 | 52 | 254 | 72.99% |

The source strongly favors large vehicles. Only three validation small-box
instances cannot support a stable distant-forklift performance claim. Acquire
more independent small/far-view vehicles rather than manufacture test coverage
through crops or repeated adjacent frames.

- **Occlusion:** 212/348 forklift rectangles have at least 10% area intersected
  by a single person rectangle. This is only an overlap proxy, **not 212 verified
  occluded forklifts or a physical visible-area fraction**. Visual examples include
  workers (#255/#523), scaffolding (#664), stock (#148/#819), and load/operator
  overlap (#953). Multiple rectangles and view order make exact occlusion unknown.
- **Image borders:** 167 boxes touch within 0.02 native pixel of an edge after
  measurement clipping. This is a border-contact proxy, not a verified truncation
  count. Portrait close-ups (#542/#871) provide obvious limited-context examples.
- **View:** sampled elevated aisle/oblique views (#7/#32/#148/#843) coexist with
  near-eye-level side/portrait construction views (#304/#542/#890). All eight
  forklift-only examples have a strong side/near-eye-level asset bias; they do not
  represent diverse real fixed CCTV. No camera calibration or physical angle in
  degrees is available; no corpus-wide angle distribution is invented.
- **Lighting:** forklift-box 8-bit grayscale means have min/p10/median/p90/max
  **36.74 / 78.13 / 103.88 / 128.50 / 185.92**. These are RGB-image luma proxies,
  not lux or camera exposure measurements. Dark vehicle paint/background also
  lowers the mean. Visually screened cases include warm/dim interiors (#17),
  cool/dim aisles (#47/#181), window backlight (#233/#744), overexposed doors
  (#837), and daylight/shade (#304/#905). Night/IR coverage is not verified.

`outputs/quality_review/forklift_features.csv` retains per-box sizes, luma, overlap
and border indicators. Automatic `camera_angle` and `occlusion` fields remain
`unreviewed`; the separate manual appearance observations are not physical labels.
**Every local image's real/generated origin remains unknown.**

## 4–6. Supplementary sources and evaluation coverage

The [publisher/license research](supplementary-data-research.md) compares five
sources and distinguishes documented real video from ready object annotations.
No candidate is promoted as already downloaded, box-audited or proven disjoint.
Named real-world test-footage candidates are recorded in
`configs/evaluation_cohorts.json`; obtaining and annotating them needs approval.

The local diagnostic manifest includes all eight forklift-only images (all
publisher train, unknown origin) and the one construction negative. **There is
no verified local empty-warehouse cohort and no independent real test footage
acquired.** The empty-warehouse entry is deliberately empty rather than populated
with a construction image or fabricated examples.

Proposed acquisition minimums are 100 adjudicated frames each for empty
warehouses, forklift-only/no visible person, both targets and person-only, spread
across independently identified clips/sites/views. These are **future targets,
not existing counts**; availability must be checked after bounded acquisition
approval. Include hard negatives: pallet trucks, rollers, cars/trucks, empty
forklift seats, PPE hanging on racks, posters, reflections and backlit structures.
Never convert cars/trucks or pallet trucks into forklift labels.

For negative-only slices, report per-class false positives/image and false-positive
frames/minute on retained video. AP is undefined without that class's ground
truth. For forklift-only slices, add forklift recall and person false positives;
do not report zero person AP as if it were measured accuracy. Set confidence on
grouped validation, then freeze it for all test slices. No tracking is needed.

## 7. Targeted sampling and augmentation proposals

`configs/quality_strategy.json` is an explicit **inactive experiment proposal**.
No source duplication, augmentation or sampler is applied in this phase.

1. **Collect missing diversity first:** verified real small/far forklifts,
   elevated/front/rear CCTV, partial occlusion, loading-door glare, low light and
   empty aisles. A 7.02:1 instance ratio cannot be solved by endlessly repeating
   the same forklift asset.
2. **Group-capped train-only oversampling:** compare weights 1×/2×/3× for
   forklift-positive images after provenance and splits are locked. On the
   *current publisher train counts* (201 positives / 599 others), this changes
   expected image exposure from 25.1% to approximately 40.2%/50.2%. It does not
   make person/forklift instance counts 1:1 because many images contain both.
   Cap per independent scene/template and log effective image/object exposure.
   Ultralytics' global `cls` loss multiplier is not a per-class balancing sampler.
3. **Keep the existing baseline first.** Ablate moderate mosaic (0.2 versus
   baseline 0.5, disabled for the last 10 epochs), mild HSV changes, camera-like
   blur/JPEG compression and modest crops/scales. Review every changed box and
   preserve visible targets; do not introduce missing labels through cropping.
4. **Do not over-distort:** no vertical flips, heavy rotations, extreme perspective,
   or unreviewed pasted occluders. Existing horizontal flipping may be ablated
   for camera-direction bias. A higher-resolution small-object experiment is
   separate: record VRAM, speed and model-selection cost, not just AP.
5. Compare one change at a time on grouped validation using per-class metrics,
   small-forklift recall, lighting/view slices and negative-scene false positives.
   Validation/test retain natural distributions and are never augmented or
   oversampled. No improvement claim is made without future measurements.

Ultralytics documents the relevant transform controls and notes optional
Albumentations behavior; pin the environment and inspect actual settings rather
than assuming every augmentation is disabled or installed. See the
[official augmentation guide](https://docs.ultralytics.com/guides/yolo-data-augmentation/).

## 8. Leakage-prevention protocol

- Assign `source_dataset`, `site`, `camera`, `recording_session`, `parent_video`,
  `event`, `frame_id`, timestamp and `generation_template` where applicable.
  Unknowns stay quarantined. A unique filename is not a scene identity.
- Split entire related components **before frame sampling or augmentation**.
  Merge all cameras of the same event/site session and all derivative crops,
  re-encodings or re-renders with their parent. Keep continuous videos intact.
  Prefer a completely unseen facility/camera layout for final test.
- Compare exact bytes, decoded pixels, near copies and semantic scene/asset
  similarity across every source. Conservative pHash alone misses reused assets.
  The eight similar forklift-only cases are quarantined as one candidate group.
- Keep test-only footage isolated from annotation debugging that drives training
  choices; do not mine its failures into training and still call it held out.
- The existing preparer already groups related source IDs and near copies.
  Cloud staging additionally rejects a `source_group` crossing splits even if
  different component IDs claim otherwise, and preserves manifest identity.

No new partitions are assigned to the unknown-provenance source. No real-only
holdout is certified, and no existing gate is bypassed.

## 9. Prepared Colab notebook

Open `notebooks/factoryshield_yolo11n_colab.ipynb` in Colab. It reuses the existing
training planner/executor through `cloud_training.py`, not an alternative hidden
training loop. All cells have empty execution counts/outputs.

- Installation, staging and exporting are off; training approval is an empty
  string and quality approval is false. Default Run-all performs none of them.
- Future cloud upload requires consent for the trusted project sources, local
  nano checkpoint and **separately reviewed two-class prepared dataset**, not
  the original 12-class source or this proposal CSV.
- Manifest/checkpoint hashes are pinned; cloud staging creates a fresh copy,
  changes only its `data.yaml` root and validates labels, review, groups and
  real-only held-out origins. No dataset URL hooks or automatic model downloads.
- Explicit CUDA preflight rejects CPU fallback. GPU/RAM/disk/environment are
  recorded; existing FP32 batch-8/640/50-epoch settings remain the baseline.
  CPU inference measurements do not predict a particular Colab GPU's duration.
- Separate approval token plus completed quality approval are necessary before
  the existing guarded trainer can run. Neither is granted by this notebook.
  Save artifacts to an explicitly chosen persistent destination after training.
- Python >=3.12 is required by NumPy pins; importing trusted source files avoids
  changing the desktop package's >=3.13 requirement. CUDA PyTorch is retained,
  not replaced by the Windows CPU build. This is not a complete cloud lockfile.

Colab GPU access/session limits fluctuate; no specific accelerator or runtime is
promised. See [Colab's FAQ](https://research.google.com/colaboratory/faq.html).
Notebook syntax/default gates and fixture staging are tested locally; **actual
Colab installation, GPU execution and model training are not tested or claimed**.
Training/evaluation API decisions follow the
[Ultralytics training documentation](https://docs.ultralytics.com/modes/train/).

## Reproduction and function guide

```powershell
# First generation into a new output directory; preserves the raw dataset
.\.venv\Scripts\python.exe scripts/review_dataset_quality.py

# Bind the explicit completed visual log to matching evidence once
.\.venv\Scripts\python.exe scripts/review_dataset_quality.py --review-log reviews/phase2d_visual_review.json

# To repeat, choose a fresh directory; existing human evidence is never overwritten
.\.venv\Scripts\python.exe scripts/review_dataset_quality.py --output outputs/quality_review_v2

.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The first two commands are already completed here; repeating them against the
same outputs intentionally refuses overwrite. Open
`outputs/quality_review/previews/index.html`, `flags_01.jpg`…`flags_08.jpg`, and
`strata_01.jpg`…`strata_06.jpg`. Previews carry unknown origin and publisher
attribution; they are annotation displays, not detector predictions.

| Function | Purpose |
| --- | --- |
| `clipping_proposal` | Compute exact, unapplied row-level numerical correction proposals. |
| `forklift_features` | Measure clipped pixel size/luma/overlap without inventing occlusion or provenance. |
| `select_strata` and nested `add` | Choose repeatable diagnostic cohorts and retain all selection reasons. |
| `save_grid` / `flag_crop` | Render labeled grids and magnified original flagged regions. |
| `prepare_review` | Verify immutable input, then write fresh measurements/proposals/previews only. |
| `record_review_status` | Check evidence identity and exact visual coverage; preserve expert-signoff status. |
| `quality_review.main` | Expose preparation and explicit-log recording through the CLI. |
| `stage_cloud_dataset` | Validate a hash-approved new cloud copy without modifying uploaded data. |
| `run_approved_training` | Require separate training/quality authorization before the existing executor. |

Every function and test has a purpose docstring. New fixture tests cover decimal
clipping, size/luma/overlap semantics, reproducible negative cohorts, evidence
coverage, overwrite protection, cloud relocation, source-video leakage, unknown
provenance/download hooks, explicit training gates and harmless notebook defaults.

## Readiness

Phase 2D preparation and documented visual screening are complete. **Expert
adjudication, reliable per-image origin, independent empty-warehouse footage and
a curated derivative remain outstanding data-acquisition/review work.** The raw
dataset stays byte-identical, and training remains stopped.
