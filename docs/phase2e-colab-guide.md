# Phase 2E: preliminary YOLO11n baseline preparation and Colab guide

**No training was launched locally and nothing was uploaded automatically.**
This phase prepares a separate runnable baseline, not a provenance-certified
deployment dataset. Real/generated origin and independent scene separation are
unverified. All future results are **preliminary validation**, not independent
test accuracy or industrial safety evidence.

## Separate dataset and verified changes

New dataset: `data/baseline/factoryshield_yolo11n_v1`. Raw images/labels/archive
remain untouched; the stricter reviewed-real preparation and Phase 2D notebook
are unchanged. A separately named preliminary profile explicitly permits unknown
origin for this exploratory baseline. It cannot pass the strict real-holdout
validator and never claims unknown images are real.

| Split | Images | Person instances | Forklift instances |
| --- | ---: | ---: | ---: |
| Train | 799 | 1,958 | 274 |
| Validation | 197 | 470 | 63 |
| Independent test | 0 | — | — |

The publisher's train/validation assignment is retained. Four unresolved images
are quarantined, not silently relabeled: #97 (telehandler taxonomy), #819/#837
(possible missing/ambiguous vehicles), #905 (extent/occlusion policy). Reasons
and source paths are in `exclusions.json`. The eight related-asset forklift-only
cases remain together in publisher train. Exact and pHash cross-split screening
is enforced, but unknown related scenes can still leak; independence is not proven.

Only the **94 verified numerical boundary-rounding corrections** are applied in
copied source-label derivatives. Each overshoot is exactly 0.000005 normalized
units; clipping to [0,1] and eight-decimal reconstruction do not invent object
locations. Every before/after row, source-label hash and reason is recorded in
`changes.json`. Corrected 12-class label copies are retained in
`corrected_source_labels/` for auditability.

The training labels contain only **0: person / 1: forklift**. Of the 94 numerical
fixes, **71** affect retained target rows; 23 affect PPE rows that are omitted from
the two-class labels. `class_transforms.json` logs every image's mapping, omitted
PPE counts and label hashes. These schema transformations are separate from
annotation corrections. No guessed missing boxes, class substitutions, image
edits, oversampling or offline augmentation are applied.

`manifest.json` binds images, target labels, corrected copies, change/exclusion
logs, attribution and visual-review evidence to hashes. `data.yaml` is portable
JSON-compatible YAML with no root tied to Windows and **no test or download hook**.
The source license/attribution and changes are retained.

## Local preparation commands (already performed)

```powershell
.\.venv\Scripts\python.exe scripts/prepare_baseline.py build
.\.venv\Scripts\python.exe scripts/prepare_baseline.py validate
.\.venv\Scripts\python.exe scripts/prepare_baseline.py package
```

Build/package refuse existing outputs; use new `--output` and `--archive` paths
for a new version. The packaging command requires the existing local pretrained
`yolo11n.pt` with the pinned SHA-256. No model/dataset download is attempted.

Bundle: `outputs/colab/factoryshield_phase2e_bundle.zip`.
Identity sidecars: `.zip.sha256` and `.manifest.json`. The ZIP contains:

```text
factoryshield_phase2e/
  dataset/                  images, two-class labels, manifest, audit logs/notices
  runtime/factoryshield/    project code used by the notebook
  weights/yolo11n.pt        existing pretrained initialization, NOT trained best.pt
  training_recipe.json
  requirements.txt
  notices/                  dataset/model/library licensing context
  bundle_manifest.json      every payload member's identity
```

All bundle member timestamps are fixed for reproducible packaging. Hash checks
are not a substitute for trust in uploaded Python/checkpoint files: only use
this project's known local bundle. Use a fresh Colab runtime, not one with an
unrelated `factoryshield` package imported. Do not upload private footage without
permission; publisher license declarations do not guarantee all underlying rights.

## Step-by-step Colab execution

1. Open **`notebooks/factoryshield_phase2e_baseline_colab.ipynb`** in Google
   Colab using File → Upload notebook. This uploads only the notebook you select;
   no script uploads data on your behalf.
2. Select Runtime → Change runtime type → **GPU**. Use Python >=3.12. GPU
   type/session duration is not guaranteed; see the [Colab FAQ](https://research.google.com/colaboratory/faq.html).
3. In the Files sidebar, **manually upload** the local bundle ZIP to `/content`.
   There is no need to upload the raw archive or mount Drive. Ensure runtime
   disk has room for the ZIP, extracted copy and results (roughly 3–5 GiB budget).
4. Run the settings cell. Paste the exact local `.zip.sha256` value into
   `EXPECTED_BUNDLE_SHA256`. Keep training authorization empty. The local
   preparation report also records the archive size/hash; do not invent a new
   expected hash from an untrusted file.
5. Set `INSTALL_DEPENDENCIES=True`, rerun identity/install cells. They check
   for CUDA, install the five direct pins and run `pip check`. The existing
   CUDA-enabled PyTorch/torchvision are not replaced with the desktop CPU build.
   Before model loading the training helper disables telemetry and external
   logging integrations, sets offline mode, and rejects inherited Ultralytics
   cloud credentials so checkpoints/data are not automatically uploaded.
   If pip asks for a restart, restart, rerun settings/identity and then proceed;
   do not ignore import or dependency errors. This is not a complete cloud lock.
6. Set `EXTRACT_BUNDLE=True` and run identity/extraction/preflight. It verifies
   the externally pinned ZIP, rejects unsafe/duplicate paths or existing output,
   checks CRC and every member, then validates the dataset. Check the table above
   against displayed counts. On a repeated extraction, choose a fresh destination
   or continue using the existing verified `bundle_root` in the same session;
   do not overwrite it.
7. Inspect the displayed recipe. **30 epochs, 640px, seed 42, batch 4,
   CUDA:0, FP32**, workers=0, no RAM cache, AdamW, no early stopping. Preflight
   requires >=8 GiB total / >=4 GiB free VRAM. These are planning guards, not a
   proven memory fit. On OOM, stop and prepare/log a separate smaller-batch recipe;
   the baseline does not silently alter batch size or fall back to CPU.
8. Acknowledge limitations by setting `ACKNOWLEDGE_PRELIMINARY=True`. Only when
   ready to launch the GPU run, set
   `TRAINING_AUTHORIZATION='RUN_PHASE2E_PRELIMINARY_GPU_BASELINE'` and run the
   training cell deliberately. **Do not run training on the local CPU.** No
   execution is performed by this preparation task or by notebook defaults.
9. Watch training and runtime disk. `best.pt`/`last.pt` save automatically;
   `save_period=5` adds periodic checkpoints. Checkpoints live in Colab runtime
   storage, which is ephemeral. Use the Files sidebar to download periodically
   if needed; there is no automatic upload, Drive backup or silent resume.
10. After training, the same cell validates the **actual best checkpoint**, writes
    metrics/plots and builds `factoryshield_phase2e_results.zip` under the run
    directory. Download it manually from the Files sidebar, or enable the final
    link cell and click its link. If interrupted, available checkpoints remain
    under `training/yolo11n_baseline_seed42/weights`; a missing completed export
    must not be mistaken for a successful run.

Changing settings cells resets variables: after restarting, re-enter paths/hash
and controls deliberately. A new experiment uses a fresh `RUN_OUTPUT`. Existing
run directories are refused. GPU/software differences can change results despite
seeded deterministic settings; no exact runtime or accuracy is promised.

## Augmentation and preliminary evaluation

The packaged recipe fixes moderate mosaic 0.2 (off during the final ten epochs),
mild HSV, translation/scale and horizontal flip **in training only**. No vertical
flips, extreme perspective, MixUp, CutMix, copy-paste, additional Albumentations,
or validation augmentation. Validation uses original images with the model's
normal deterministic preprocessing and `augment=False`.

After training, output includes:

- `best.pt`, `last.pt`: actual checkpoints, never pretrained files renamed as trained.
- `metrics.json` and `per_class_metrics.csv`: precision, recall, mAP50 and
  mAP50-95 per evaluated class plus aggregate summaries. Missing classes are
  `null`, not filled using overall AP.
- `confusion_matrix.png` and JSON counts: predicted rows / true columns, with
  background. Confidence floor 0.001, matching IoU 0.5; NMS IoU is separately 0.7.
- `results.csv` and `loss_curves.png`: actual training/validation box, class and
  DFL losses, with numeric axes and legends. Ultralytics' original SVG plots
  remain in the training/evaluation directories as well.
- `inference_manifest.json`: class order, best-checkpoint hash and preliminary warning.
- Experiment configuration, hardware/environment versions, dataset manifest,
  corrections, exclusions and attribution/license records.

Validation selects best.pt and is reused to report its performance. It is
**not independent test evaluation**, and per-class P/R summaries use Ultralytics'
maximum-F1 operating point rather than a certified deployment confidence. Unknown
origin, possible remaining missing boxes, few small forklifts, class imbalance
and unresolved scene overlap limit any generalization claims. Do not interpret
the loss curves or mAP as collision-risk or industrial safety validation.

No measured accuracy, loss curves or trained `best.pt` exist locally yet.
Those artifacts can only be generated once the user actually runs the GPU
experiment. Future output is never fabricated to satisfy the preparation step.

## Export back to ForkSight AI

After manually downloading/unzipping the results, copy its **actual** `best.pt`
to `models/factoryshield_phase2e_best.pt`, retain `inference_manifest.json`, and
check the SHA-256 before loading it. Then run existing local inference:

```powershell
.\.venv\Scripts\python.exe -m factoryshield --video "C:\videos\warehouse.mp4" --detect --model models/factoryshield_phase2e_best.pt --device cpu --confidence 0.5

.\.venv\Scripts\python.exe scripts/benchmark_models.py --models models/factoryshield_phase2e_best.pt --devices cpu --max-frames 100 --warmup 5 --repeats 3 --output outputs/benchmarks/phase2e_local.json
```

These are **inference**, not CPU training. The benchmark's default synthetic input
measures speed only; add `--video` with representative, authorized footage for a
realistic latency workload. Neither speed nor preliminary validation certifies
factory safety. No tracking or collision prediction is added.

## Verification and architectural decisions

`baseline_dataset.py` and `baseline_training.py` intentionally use a separate
profile: the earlier real-only validator/notebook and source dataset stay intact.
Every function has a purpose docstring. Preparation/packaging has no training or
network API. The sole training helper requires an exact authorization token,
explicit preliminary acknowledgment and CUDA **before** model loading. Notebook
defaults are tested as nonexecuting. PNG charts use existing OpenCV, avoiding
an unnecessary plotting dependency; all plotted values come from real output CSV
or validation counts. Functional tests use tiny fixtures and mocked models only.

Implementation follows the official [YOLO11 model](https://docs.ultralytics.com/models/yolo11/),
[training](https://docs.ultralytics.com/modes/train/) and
[validation](https://docs.ultralytics.com/modes/val/) documentation and the installed
8.4.250 API. Actual GPU operation and end-to-end Colab execution have not been
verified on this CPU-only machine. No new training performance is claimed.
