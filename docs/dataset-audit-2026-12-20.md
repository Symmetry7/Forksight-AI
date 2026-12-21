# Construction-PPE dataset audit

Audit date: **2026-12-20**. Project: `C:\Users\KIIT\FactoryShield`.
The approved source archive was downloaded and extracted. **No model training,
backpropagation, optimizer steps, or trained-model accuracy evaluation ran.**
Inference-only CPU timing used existing local pretrained checkpoints.

## Executive findings

- **1,000 images:** 991 annotated with a person, 247 with a forklift, 239 with both.
- **Real/generated proportions cannot be verified. All 1,000 image origins are
  unknown, including all 200 validation images.** The publisher describes a mixed corpus.
- No corrupted images, exact duplicate images, missing labels or orphan labels.
- 94 annotation rows in 87 images exceed strict box boundaries by just
  **0.000005 normalized units**: rounding-scale issues, not evidence of grossly bad boxes.
- Person/forklift instances are imbalanced **7.02:1**. Only one image has neither target.
- No test split exists. No independent, real-only holdout can currently be certified.
- CPU training is the available path in the installed stack. Broad 50-epoch
  planning budgets are **4–16 hours for YOLO11n**, **9–37 hours for YOLO11s**;
  these are extrapolations, not measured training durations.

## Release identity and integrity

Source: [Ultralytics Construction-PPE documentation](https://docs.ultralytics.com/datasets/detect/construction-ppe/),
November 2026 release. Archive:
`https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip`.

- Local archive: `data/raw/construction-ppe.zip`, **647,666,037 bytes** (~618 MiB).
- SHA-256: `e5817aa9c73f33e525d76ca6bc6af4e4eac9dcea9bcfef1cfd1a71c09fbc1232`.
- Extracted root: `data/raw/construction-ppe`.
- 2,004 files: 1,000 images, 1,000 label files, README, license, schema, manifest.
- Archive CRC check passed. Every extracted file, including labels/notices,
  matches its original ZIP member byte-for-byte.
- All 1,000 image hashes and annotation-row counts match the publisher manifest.
  Published dimensions match where supplied; dimensions are absent for 293 entries.
  No duplicate or unmatched manifest keys were found.
- All images decode with both OpenCV and Pillow. Dimensions range from
  1,152–2,048 pixels wide and 848–2,048 pixels high.

The archive's README and `LICENSE.txt` declare **CC BY 4.0** for images and
annotations. Attribution: Ultralytics Construction-PPE Dataset, Ultralytics team,
November 2026. Original files/notices are preserved. Previews add target boxes,
banners, resizing and contact sheets; they are adaptations, not original images.
The license declaration does not establish image capture provenance.

## 1–3 and 7. Target image counts and publisher splits

These are **annotation-derived image counts**, not an independent certification
that every physical person/forklift was correctly and completely annotated.
`Person` includes workers and operators, not just people actively walking.

| Split | Images | Person-positive | Forklift-positive | Both | Neither | Person boxes | Forklift boxes | All-class boxes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 800 | 791 | 201 | 193 | 1 | 1,962 | 275 | 11,902 |
| Validation | 200 | 200 | 46 | 46 | 0 | 481 | 73 | 2,961 |
| Test | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **Total** | **1,000** | **991** | **247** | **239** | **1** | **2,443** | **348** | **14,863** |

The mutually exclusive cohorts are 752 person-only, 8 forklift-only, 239 both,
and 1 neither. All eight forklift-only images are in train. The one neither-target
image contains PPE hanging on a fence; sampled visual inspection did not identify
a missing person there. Publisher partitions remain unchanged: **80% train,
20% validation, 0% test**. No new splits or prepared two-class dataset were created.

## 4. Real versus generated: unverified

| Evidence category | Train | Validation | Test | Total |
| --- | ---: | ---: | ---: | ---: |
| Verified real | 0 | 0 | 0 | 0 |
| Verified generated | 0 | 0 | 0 | 0 |
| **Unknown origin** | **800** | **200** | **0** | **1,000** |

Zero verified examples does **not** mean there are no real or generated images.
The supplied README explicitly says human-collected and generated images are
combined, but gives no proportions or per-image identities. All 1,000 manifest
entries lack capture/generation provenance and scene/source IDs. Inspected EXIF
and textual source/prompt tags are empty; only basic JFIF metadata is present.
External capture records or original source links are not supplied.

Photographic appearance, CCTV-like timestamps, filenames, or visual generation
artifacts cannot establish origin. **Validation is not claimed to be real.**
The blank review template preserves `origin=unknown`, empty groups, and
`reviewed=false`; no heuristic labels were substituted to pass preparation gates.

## 5. Class imbalance and annotation quality

| Source class | Train boxes | Validation boxes | Total boxes |
| --- | ---: | ---: | ---: |
| helmet | 1,282 | 294 | 1,576 |
| gloves | 1,548 | 381 | 1,929 |
| vest | 1,476 | 340 | 1,816 |
| boots | 2,003 | 481 | 2,484 |
| goggles | 612 | 139 | 751 |
| Person | 1,962 | 481 | 2,443 |
| no_helmet | 634 | 179 | 813 |
| no_goggle | 265 | 82 | 347 |
| no_gloves | 839 | 203 | 1,042 |
| no_boots | 569 | 178 | 747 |
| forklift | 275 | 73 | 348 |
| no_vest | 437 | 130 | 567 |

People occur in 99.1% of images, forklifts in 24.7%. Forklifts are only **12.47%**
of target instances (348 / 2,791). Person-to-forklift box imbalance is 7.02:1
overall, 7.13:1 in train and 6.59:1 in validation. The scarce forklift-only and
background-negative coverage limits false-positive assessment. Do not balance
by splitting adjacent/related images across holdouts.

**Complete automated structural checks:** all annotation files and 14,863 rows
were inspected for field count, finite values, class IDs, normalized dimensions,
edge bounds, duplicates and near-identical overlapping target boxes.

- 94 strict geometry flags (**0.632% of rows**) affect 87 images: 70 train,
  17 validation. Flags comprise 60 person, 11 forklift and 23 PPE boxes.
- Every flagged edge overshoots by approximately 0.000005 normalized units
  (at most ~0.0103 pixel at this release's maximum dimension), consistent with
  five-decimal export rounding. No other row-format/class/nonfinite defect was found.
- The existing importer uses a 0.000001 boundary tolerance and therefore
  **correctly refuses this unchanged source**. Source annotations were not
  silently clipped, dropped or rewritten. A reviewed, separately versioned
  curation must explicitly resolve these flags before preparation.
- Strict-valid counts are 2,383 person and 337 forklift boxes, compared with
  raw counts of 2,443 and 348. Reported image totals above retain raw annotations;
  silently discarding flagged rows would produce misleading counts.
- No missing/empty/orphan labels, exact duplicate annotation rows, or same-class
  target pairs with IoU >= 0.95 were found among strict-valid boxes.
- Among strict-valid targets, 90 boxes have native area below 32×32 pixels;
  none has a minimum native side below four pixels. Small distant workers and
  occluded operators remain important manual-review cases after resizing.

**Visual screening:** the seeded random grid (16 images) and stratified grid
(25 images) cover **41 distinct images**. Several individual samples were also
inspected at higher resolution. Target boxes generally align with visible
people/forklifts in this screen, including an occluded forklift operator. Some
boxes touch image edges, and distant-worker cases are hard to judge on grids.
The eight forklift-only examples show a visually similar forklift asset across
different backgrounds; scene/template grouping requires investigation.

This is not an exhaustive expert semantic review of all boxes. Missing objects,
class confusion, subtle box tightness, asset reuse and generation artifacts
cannot be ruled out. Publisher claims of human/AI-assisted review are recorded,
not independently certified. No precision/recall/mAP is inferred from the audit.
The sample is not exclusively fixed monocular industrial CCTV; many images are
close-ups or construction views, so deployment-domain fit remains unproven.

## 6. Duplicates, corruption and leakage

| Check | Result |
| --- | ---: |
| Corrupted images, OpenCV plus Pillow decoding | 0 |
| File-exact SHA-256 duplicate groups | 0 |
| Decoded-pixel-exact duplicate groups | 0 |
| 64-bit DCT pHash candidates, Hamming distance <= 6 | 0 |
| Cross-split candidates under that same pHash rule | 0 |

No source images were deleted. A conservative pHash threshold is only a screening
heuristic: crops, different viewpoints, neighboring frames and reused generated
assets can evade it. **Zero candidates does not prove zero train-validation
leakage.** Source-scene/generation-template IDs are unavailable, so source-group
independence and real-only holdouts cannot be verified. A true deployment-camera
test set is still required after explicit provenance and annotation review.

## 8. Machine resources

Windows WMI inventory is saved in `outputs/dataset_audit/hardware_windows.json`.
Final RAM/disk snapshot: **2026-12-20 17:46:58 UTC** (23:16:58 IST), saved in
`outputs/dataset_audit/hardware_final.json`. Available values fluctuate with apps.

| Resource | Observed |
| --- | --- |
| CPU | AMD Ryzen 7 8840HS; 8 physical cores / 16 logical CPUs |
| OS | Windows 11, build 26300, x86-64 |
| RAM | 31.28 GiB OS-visible total (~32 GB nominal); **13.87 GiB available** at final snapshot |
| GPU | Windows reports AMD Radeon(TM) Graphics; processor identifies Radeon 780M integrated graphics |
| Reported adapter memory | **512 MiB** from Win32_VideoController.AdapterRAM |
| Shared GPU memory / currently free VRAM | **Not verified**; AdapterRAM is not a shared-memory budget/free-memory measurement |
| CUDA GPU/VRAM available to installed PyTorch | **None**; PyTorch 2.16.0+cpu, CUDA unavailable, zero CUDA devices |
| Workspace C: disk | 443.78 GiB total; **12.45 GiB free** after download/extraction/previews |

No NVIDIA controller was reported by WMI and `nvidia-smi` was not found. The
existing ForkSight AI device interface supports CPU/CUDA, not AMD DirectML;
the integrated GPU is **not an available training accelerator in this stack**.
No GPU drivers, PyTorch builds or system settings were changed. Training RAM
usage was not measured; inference memory is not a training-memory estimate.

The remaining disk space is thin for Windows plus long training runs. Keep
`cache=False`, avoid image RAM caches, and free another 10–20 GiB before a long
training experiment. Nothing was automatically deleted to make space.

## 9. Revised training estimates: no training performed

An inference-only workload sampled 30 audited images with seed 42, letterboxed
them to 640×640 and encoded a local MJPEG clip. Existing YOLO11n/s COCO weights
were evaluated on CPU, FP32, batch 1, four verified PyTorch/OpenCV threads,
five warm-ups and three fresh-process repeats per model. The retained timing
run occurred after the dataset audit completed, without another benchmark or
test process running. Clip/source/model hashes and raw samples are retained.

| Model | Mean prediction latency across repeats | Completed-frame FPS range | Peak sampled process RSS | Extrapolated 50-epoch CPU budget |
| --- | ---: | ---: | ---: | --- |
| YOLO11n | 83.34 ms/image | 11.05–11.46 | 323.41 MiB | formula 3.8–15.3 h; budget **4–16 h** |
| YOLO11s | 200.48 ms/image | 4.86–4.86 | 417.21 MiB | formula 9.0–36.8 h; budget **9–37 h** |

These COCO checkpoints do **not** detect forklifts as a trained class. This run
measures computational cost only, not person/forklift accuracy. The prepared
two-class model's actual training throughput and memory remain unmeasured.

Scenario: original publisher sizes of 800 train / 200 validation, 50 epochs,
640-pixel FP32 training, no RAM cache, Windows-safe workers=0. This is a resource
scenario, **not approval to train on the uncertified publisher split**. The
planned recipe's batch 8 differs from batch-one prediction timing.

```text
seconds = 50 × (800 × measured_prediction_seconds × training_multiplier
                + 200 × measured_prediction_seconds) × overhead
training_multiplier = 3–8 (assumed, not measured)
overhead = 1.25–2 (assumed, not measured)
```

Prediction includes preprocessing/postprocessing; it is not a pure training
forward pass. Backward/loss computation, unfused training architecture, batch
effects, augmentation, validation metrics, disk I/O, checkpoints, laptop power
and thermal limits can move actual time outside this range. Early stopping or
a different curated split changes the image-pass count. Only a separately
approved training pilot can calibrate optimizer-step time. Previous generic
CUDA estimates of 1–3 / 2–6 hours do not apply to this CPU-only setup.

## Artifacts and reproduction

All bulky artifacts stay under ignored `data/` and `outputs/` directories:

- `outputs/dataset_audit/audit.json`: complete machine-readable audit.
- `outputs/dataset_audit/image_records.json`: per-image hashes, metadata, all
  label counts, valid/preview boxes and individual defect locations.
- `outputs/dataset_audit/image_counts.csv`: searchable per-image target counts.
- `outputs/dataset_audit/provenance_review.csv`: unfilled human-review template;
  repeat audits never overwrite it.
- `outputs/dataset_audit/previews/random_preview.jpg`: reproducible random grid.
- `outputs/dataset_audit/previews/stratified_preview.jpg`: target coverage grid.
- `outputs/dataset_audit/previews/index.html`: 41 annotated sample links.
- `outputs/dataset_audit/previews/overview_01.jpg` through `overview_50.jpg`:
  generated annotated overviews covering all 1,000 images, not a claim of full
  manual review. `selection.json` records sample indices and seed.
- `outputs/dataset_audit/hardware_inference.json`, `hardware_sample.json`,
  `hardware_sample.avi`, `training_estimates.json`: timing inputs/results/method.

Previews use **green person / orange forklift** publisher boxes, no predictions
or confidence scores. All say **origin UNKNOWN**. `[bounds]` identifies strict
geometry flags; rendering naturally clips at image boundaries without editing
the original annotation files. The random selection was not cherry-picked.

```powershell
# Source is already extracted; reports/previews refresh, source stays unchanged
.\.venv\Scripts\python.exe scripts/audit_dataset.py

# Existing local models only; inference benchmark, never training
.\.venv\Scripts\python.exe scripts/benchmark_audit_hardware.py

# Tiny local fixtures and mocked models only; no dataset/model download
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The new audit functions each have purpose docstrings. Extraction verifies ZIP
identity/paths/CRC; parsing separates raw counts from strict-valid boxes; metadata
inspection preserves unknown provenance; fingerprinting screens duplicates;
preview functions render reproducible publisher annotations; hardware snapshots
separate system RAM, adapter memory and CUDA capability. The hardware script
reuses the existing isolated-process benchmark instead of adding a training loop.

Validation: **73 unit tests passed**, `pip check` reported no broken requirements,
and Python compilation completed. Eight new audit tests cover geometry/counting,
duplicates, corrupt images, unknown provenance, source integrity, extraction
rejections, preservation of human review, and preview generation.

## Readiness decision

**Audit complete; training remains stopped.** Preserve this raw release. Obtain
per-image origin and scene/template evidence, complete semantic annotation
review, resolve rounding flags in a versioned curated derivative, and acquire
an independent real deployment-camera holdout before claiming real-world
evaluation readiness. Do not label unknown validation images as real or weaken
the preparation gate just to make training runnable.
