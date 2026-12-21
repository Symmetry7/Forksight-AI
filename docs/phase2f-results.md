# Phase 2F: received baseline, integration and CPU benchmark

Recorded locally on **21 December 2026**. This phase imports the user's externally
trained result; it does **not** start training, tracking or collision prediction.
Accuracy values below are exported publisher-validation results, not a new
independent evaluation or a locally repeated full validation run.

## 1. Artifact verification

Source: `C:\Users\KIIT\Downloads\factoryshield_phase2e_results.zip` (10,229,543 bytes).
The original ZIP and all source datasets remain unchanged.
Final preservation checks compared **all 2,004 extracted raw files** against
the pinned original dataset archive: **zero mismatches, no CRC errors**
(`outputs/phase2f/raw_integrity.json`). The complete prepared baseline also
passed its existing hash/annotation/fingerprint/split validator unchanged.

| Artifact | SHA-256 |
| --- | --- |
| Downloaded results ZIP | `3073cbb163a7a5abb7d5d68a1c6a606fc301f740f4c326a6b64f8603d2b1a1b2` |
| Trained `best.pt` | `e7b3e62262a9805018fa3dc385b5a6e937ed81be60cba86c554fb71fcf3bad78` |
| Dataset manifest | `4e5c4d0ae9413c977dbe29bca989af276d573448a82728b3a5baf687ccba7766` |
| Training recipe | `4e8298dba353e0e772bb9401916c926eb9f499f3a0c60a0ef100637c1953710c` |

All **16 expected files** passed ZIP member/CRC checks. Import rejects unexpected
paths/files, duplicate names, symlinks, encryption, oversized members and
overwrites. It checks metadata **before deserializing a checkpoint**:

- Dataset manifest and recipe match the independently retained local Phase 2E
  files byte-for-byte; experiment parameters and initial pretrained digest agree.
- Correction/exclusion logs, attribution and license match the manifest's hashes.
- `best.pt` agrees with both exported weight digests; per-class CSV and JSON agree.
- Thirty finite, consecutive epochs are present; both PNG charts decode.
- Confusion-matrix true-class totals equal **470 person / 63 forklift boxes** in
  the **197 validation images**. Training contains 799 images, 1,958 person and
  274 forklift boxes. No test split is supplied.

Extracted originals: `outputs/phase2f/results/`. Machine-readable checks and
loss summaries: `outputs/phase2f/results/verification.json`.

After these checks, the trusted, user-supplied checkpoint actually loaded on CPU:
task `detect`, exact class mapping **0: person, 1: forklift**, 2,605,126 loaded
parameters. Its stored epochs/image-size/batch/seed/optimizer/learning-rate/
mosaic/AMP settings match the recipe. Details:
`outputs/phase2f/checkpoint_verification.json`.
The checkpoint's epoch field is `-1` after stripping; it cannot establish the
selected epoch. The exported experiment status `training_authorized` is a
pre-training snapshot, not a completion flag; checkpoints, history, metrics and
successful inference provide the subsequent evidence.

**Trust boundary:** ZIP checksums establish consistency and artifact identity,
not authorship, training authenticity, pickle safety or detector reliability.
Only load checkpoints from trusted sources. This is the user's provided export,
not an arbitrary downloaded model.

## 2. Separate class performance

Values are percentages, rounded only for display:

| Class | Validation boxes | Precision | Recall | mAP50 | mAP50-95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Person | 470 | 94.16 | 88.30 | 93.29 | 76.97 |
| Forklift | 63 | 79.65 | 79.37 | 81.16 | 59.29 |
| Two-class macro mean | 533 total | 86.91 | 83.83 | 87.22 | 68.13 |

Precision/recall are Ultralytics' summary at its maximum-F1 confidence operating
point, **not measured precision/recall at CLI confidence 0.5**. Validation uses
confidence floor 0.001, NMS IoU 0.7; AP evaluates the ranked predictions.

Forklift trails person by **12.13 percentage points mAP50** and **17.68 points
mAP50-95**. The larger gap at stricter box overlap is consistent with less
reliable forklift localization as well as detection. Only 63 validation forklift
instances support that estimate, versus 470 people (7.46:1 instance imbalance).
It is not a reliable estimate for distant/occluded warehouse CCTV forklifts.

## 3. Confusion matrix inspection

The extracted PNG was visually inspected and agrees with JSON counts. Rows are
**predicted**, columns **true**; these are object counts, not image counts:

| Predicted / True | Person | Forklift | Background |
| --- | ---: | ---: | ---: |
| Person | 451 | 1 | 2,126 |
| Forklift | 2 | 57 | 875 |
| Background | 17 | 5 | 0 |

At the matrix's **0.001 confidence / 0.5 matching IoU**, there are 451 correctly
matched people and 57 correctly matched forklifts, 2 people classified as
forklifts, and 1 forklift classified as a person. Background misses are 17 people
and 5 forklifts. Including wrong-class matches, 19 person and 6 forklift labels
are not correctly classified.

The **2,126 person / 875 forklift unmatched predictions** are important: the
extremely permissive floor admits many weak candidates, including poorly
localized/unmatched boxes against the supplied labels. These are not counts of
alarm events or proof of the false-positive rate at deployment confidence 0.5.
Do not combine this matrix with the maximum-F1 summary as if they used the same
threshold. A threshold sweep and representative negative CCTV footage are still
needed before choosing an operating point.

![Exported preliminary confusion matrix](../outputs/phase2f/results/confusion_matrix.png)

## 4. Loss-curve inspection

The PNG was visually inspected; CSV values corroborate the overall decreases:

| Loss | Train epoch 1 → 30 | Validation epoch 1 → 30 |
| --- | --- | --- |
| Box | 1.08454 → 0.47990 | 0.91908 → 0.56230 |
| Classification | 0.94796 → 0.34008 | 0.75728 → 0.41169 |
| DFL | 1.23906 → 0.88270 | 1.15665 → 0.92491 |

No divergence/nonfinite loss or sustained late validation-loss rise is visible
in these 30 epochs. A train-loss step near epoch 21 coincides with the recipe's
last-ten-epochs mosaic shutdown; this is not proof of causality. Validation
classification loss reaches its minimum at epoch 29; box/DFL at epoch 30.
Lower training losses late in training are not proof that overfitting or scene
leakage is absent.

Highest CSV validation mAP50-95 is **0.68632 at epoch 28**. The separate exported
checkpoint evaluation reports **0.68131**. These are distinct evaluations, not
identical measurements; neither value has been silently substituted for the
other, and stripped checkpoint metadata does not confirm the best epoch.

CSV cumulative training-loop time is **1,264.32 seconds (21.07 minutes)**. The
exported hardware record reports a **Tesla T4**, CUDA 13.0, PyTorch 2.14.1+cu130,
Ultralytics 8.4.250. This excludes setup/upload/final evaluation time and is
received run metadata, not a GPU run observed locally. Local PyTorch is
2.16.0 CPU-only; NumPy is 2.5.5 versus training's 2.4.6. Byte-identical metrics
across these platforms are not promised.

![Exported preliminary loss curves](../outputs/phase2f/results/loss_curves.png)

## 5. Integration decisions and smoke checks

- `models/factoryshield_phase2e_best.pt` is an exact copy of verified `best.pt`.
  A neighboring `.json` retains its digest, mapping, input size and preliminary
  warning. Models/results stay Git-ignored; preserve them separately if sharing.
- Existing `VideoStream`, detector protocol, per-frame `YOLODetector` and CLI
  remain in use. The explicit `--model` path avoids silently changing the
  existing COCO nano/small defaults. The display maps `person` to `pedestrian`;
  **cars/trucks are never renamed forklifts**.
- `training_results.py` verifies/installs results without loading a neural
  network. Training orchestration is not invoked. `local_runtime.py` shares the
  existing offline/telemetry guard between training and benchmarking, avoiding
  an inference-to-training dependency. Benchmark workers use workspace-local
  settings rather than modifying the user's AppData configuration.
- `verify_custom_model.py` deterministically samples **20 forklift-positive and
  20 person-only validation images** with seed 42 and checks their image/label
  hashes. Original-resolution inference gives 91 pedestrian and 31 forklift
  detections at confidence 0.5. All four synthetic black frames give zero boxes.
- Forklift boxes appear in 17/20 forklift-positive images and 2/20 person-only
  images. These image-level observations are **not precision/recall**: box
  matching, multiple objects, annotation completeness and sampling bias matter.
- The first three sampled examples of each cohort form the preview below. In
  #908 the labeled partial person at the left edge is missed; in #997 the
  predicted forklift box includes substantial neighboring-person area. These
  are useful failure examples, not expert annotation corrections. No labels
  were edited. Image provenance remains unknown regardless of appearance.
- The actual existing headless CLI decoded all **44 frames**, reported both
  classes and reached EOF successfully. Physical webcam, GUI, local GPU and
  continuous real CCTV were **not tested**.

![Seeded publisher labels versus CPU predictions](../outputs/phase2f/readable_diagnostics/predictions_vs_labels.jpg)

## 6. CPU benchmark

Hardware verified: **AMD Ryzen 7 8840HS**, 8 physical / 16 logical cores,
31.28 GiB OS-visible RAM; Windows 11. CPU-only PyTorch 2.16.0,
Ultralytics 8.4.250, OpenCV 5.1.0.95, NumPy 2.5.5.

Fixed workload: batch 1, FP32, 640px, confidence 0.5, NMS IoU 0.7, max 300 boxes,
**four effective PyTorch/OpenCV threads**, five excluded warm-up calls,
44 frames per run, **three fresh worker processes**. No tests run concurrently
with these timed measurements. The clip consists of the selected 40 validation
images letterboxed to 640×640, encoded as MJPEG, plus four synthetic blanks.
This is a slideshow, **not temporal CCTV or an accuracy evaluation**. Encoded
benchmark frames differ from original images used for the prediction preview.

| Repeat | Mean inference ms | Median ms | p95 ms | End-to-end FPS | Peak sampled RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 80.65 | 81.57 | 89.90 | 11.65 | 318.34 |
| 2 | 81.60 | 82.77 | 87.44 | 11.52 | 319.61 |
| 3 | 80.70 | 80.28 | 88.25 | 11.66 | 318.03 |
| Combined 132 frames | **80.98** | **81.22** | **89.12** | **11.61** | **319.61 maximum** |

Inference timing includes the synchronous prediction call (preprocessing,
forward, NMS and CPU box transfer), not just the neural-network forward pass.
Its reciprocal is about 12.35 FPS, **not end-to-end throughput**. End-to-end
timing includes decoding, detection, boxes, diagnostic overlay and sampled
memory, but excludes GUI wait, startup/model loading, warm-up and final EOF read.
RSS is process resident RAM sampled after frames, not OS peak or whole-machine
RAM; no CUDA VRAM is used.

The separate headless CLI smoke reported 15.8 FPS, but skips drawing in
`--no-display` mode and does not use the benchmark's post-initialization thread
control; it is **not comparable** to the controlled rendered-pipeline results.

At these settings this machine did **not** demonstrate sustained 25/30 FPS
processing. Short-run 11.61 FPS is not a latency guarantee for larger frames,
crowds, thermal throttling or a GUI. No tracking/frame-dropping policy has been
introduced to disguise this limit.

Raw samples/environment/hashes: `outputs/phase2f/cpu_benchmark.json`.
Benchmark clip SHA-256:
`5782b6bc76e3e55fe82b3e9e3a0064e8d372d24a49748a1ae894c5b3b6aa3ae9`.
Both `diagnostics/` and `readable_diagnostics/` reproduce that same clip;
the latter improves preview label readability only.

## 7. Commands

Run from `C:\Users\KIIT\FactoryShield`. The model is **already installed**.

```powershell
# Keep inference settings in the prepared workspace-local configuration.
$env:YOLO_CONFIG_DIR = (Resolve-Path outputs/phase2f/ultralytics_config).Path
$env:YOLO_OFFLINE = 'true'

# Your own local video, interactive boxes/labels/confidence (Q/Esc to exit).
.\.venv\Scripts\python.exe -m factoryshield --video "C:\videos\warehouse.mp4" --detect --model models/factoryshield_phase2e_best.pt --device cpu --confidence 0.5 --image-size 640

# Verified local slideshow, headless EOF smoke test (no GUI rendering).
.\.venv\Scripts\python.exe -m factoryshield --video outputs/phase2f/diagnostics/validation_slideshow.avi --detect --model models/factoryshield_phase2e_best.pt --device cpu --confidence 0.5 --no-display

# Repeat the fixed CPU benchmark; use a fresh report filename.
.\.venv\Scripts\python.exe scripts/benchmark_models.py --models models/factoryshield_phase2e_best.pt --devices cpu --video outputs/phase2f/diagnostics/validation_slideshow.avi --image-size 640 --confidence 0.5 --threads 4 --warmup 5 --max-frames 44 --repeats 3 --output outputs/phase2f/cpu_repeat.json

# Reproduce seeded diagnostics without overwriting this run.
.\.venv\Scripts\python.exe scripts/verify_custom_model.py --output outputs/phase2f/diagnostics_repeat

# Validate the importer on the original ZIP, with NEW installation paths.
.\.venv\Scripts\python.exe scripts/import_training_results.py "C:\Users\KIIT\Downloads\factoryshield_phase2e_results.zip" --output outputs/phase2f/reimport --model models/phase2e_reimport.pt --expected-sha256 3073cbb163a7a5abb7d5d68a1c6a606fc301f740f4c326a6b64f8603d2b1a1b2

.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Lowering `--confidence` may recover missed objects but admit false positives;
raising it may suppress candidates but miss people/forklifts. Confidence 0.5 is
a reproducible starting point, **not a calibrated safety threshold**. To assess
real footage speed, replace the benchmark's `--video` with your actual local
file; do not assume the slideshow result transfers.

## 8. Remaining limitations and validation

- Same publisher validation was used to select checkpoints. No independent real
  test footage, verified empty-warehouse negative set, or real forklift-only
  CCTV test set is available. The four black frames are only a synthetic empty
  path check, not substitutes for empty-warehouse footage.
- **All image provenance remains unverified**, including validation. Similar
  generated assets/related scenes may remain across partitions despite earlier
  deduplication and known-group controls. Do not label these metrics real-world
  performance or certify no leakage.
- Strong person/forklift imbalance, few small validation forklifts, occlusion,
  camera angle and lighting domain shifts, taxonomy/annotation uncertainty and
  the preview's localization/miss examples limit industrial reliability.
- A `person` box does not establish walking/intent; a forklift box does not
  establish motion, depth, speed, trajectory or collision risk. No tracking,
  identities, trajectory prediction, collision logic or dashboard is added.
- No extra dataset/model download, automatic upload or local training occurred.
  Existing dataset/license notices are retained; no external repository code
  was copied in this phase. Prior licensing notes remain applicable.

**Verification:** all **115 unit tests passed** (16 new result-import tests use
fake checkpoint bytes; no model downloads/deserialization), `pip check` reports
no broken requirements, and source/scripts/tests compile. Real-model CPU smoke,
both-class rendering, zero-box synthetic frames, actual headless CLI and three
isolated CPU benchmarks additionally completed. These verify functionality,
not safety certification.

### Function guide

Every function has a purpose docstring. New workflow entry points:

| Function | Purpose |
| --- | --- |
| `bytes_sha256` | Identify archive member bytes before extraction. |
| `read_result_archive` | Enforce flat bounded export schema and ZIP integrity. |
| `analyze_history` | Check completed epochs and summarize real losses/time. |
| `verify_results` | Cross-check recipe, dataset evidence, metrics, counts and charts. |
| `import_results` | Extract verified artifacts and install an explicit non-overwriting model copy. |
| `training_results.main` | Parse import CLI paths and report errors. |
| `disable_external_logging` | Disable remote integrations/telemetry before model loading. |
| `letterbox` | Preserve aspect ratio when making square diagnostic frames. |
| `select_images` | Seed stratified validation sampling and verify sampled bytes. |
| `preview_pair` | Compare publisher labels with predictions, not expert-corrected truth. |
| `verify_custom_model.main` | Run CPU smoke inference and produce reproducible previews/slideshow. |
