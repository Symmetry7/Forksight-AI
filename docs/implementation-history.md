# Implementation history

Historical setup and phase notes. Run commands from the repository root. See [the main README](../README.md) for the current quick start.

ForkSight AI is a research prototype for real-time spatial and temporal
industrial safety intelligence. Its objective is to estimate potential collision
risks between moving objects using a fixed monocular CCTV camera.

## Current scope

**Primary application: uploaded CCTV investigation.** Upload a video from your
computer, choose progressive **Live Preview** (recorded footage, not a live
camera) or **Process & Review**, then inspect stored tracks, frame-aligned
incident evidence and JSON/CSV exports. Experimental metric analysis requires
explicit measured floor references and reliable timing/motion; otherwise risk
is **UNKNOWN**, never safe. See [CCTV demonstration guide](cctv-investigation.md)
and [architecture / reference review](cctv-architecture.md).

[Implementation validation](cctv-validation.md) and
[supplied real/synthetic footage results](supplied-cctv-results.md).
The phase descriptions below record the earlier incremental milestones.

Phase 1 reads frames from a webcam or local video and displays resolution,
processing FPS, and frame number. It also reports source FPS and total frame
count when available. Phase 2 adds optional per-frame object detection with
bounding boxes, class labels, confidence scores, and inference latency.
It now provides interchangeable YOLO11n/YOLO11s/custom detectors, CPU/CUDA
selection, completed-frame FPS, RAM/GPU memory metrics, and isolated benchmarks.
Phase 3 adds optional class-aware ByteTrack/BoT-SORT tracking, timestamped pixel
histories, IDs/trails and identical-input tracking evaluation.
Phase 4 adds a separate **synthetic-only** floor homography experiment, metric
ground-contact validation and bird's-eye visualization. Existing CCTV detection
and tracking stay unchanged and in pixels; no real-camera calibration is claimed.
Phase 5 adds synthetic calibrated motion estimation and a constant-velocity
forecast baseline, separate from the live detection/tracking pipeline.
Phase 6 adds a separate **experimental synthetic** mathematical pair-risk engine
with TCA, circular-footprint TTC, uncertainty and UNKNOWN handling.
Phase 7 adds a local React + FastAPI research dashboard, composing these existing
modules without changing them. It separates detected video from calibrated
simulation and provides experimental event logs, not physical alerts or control.
Real-world safety validation and physical control remain out of scope.
[Phase 7 demonstration guide](phase7-dashboard.md),
[Phase 3 design/results](phase3-tracking.md),
[Phase 4 calibration](phase4-calibration.md) and
[Phase 5 motion](phase5-motion.md) and [Phase 6 risk](phase6-collision-risk.md).

Phases 2B–2E add dataset auditing, two-class preparation and the preliminary
Colab baseline workflow. Phase 2F imports the user's completed GPU experiment,
verifies its artifacts, installs the custom model and measures local CPU speed.
Raw data is unchanged; no local training or tracking is started.

**Forklift limitation:** the default pretrained YOLO11 nano model detects
people but has no forklift class. The application reports this at startup.
Forklift detection requires custom detection weights with an explicit `forklift`
label. The locally imported `models/factoryshield_phase2e_best.pt` now supplies
both classes; its validation is preliminary, not independent safety validation.
See [Phase 2F results and video commands](phase2f-results.md).

## CCTV investigation dashboard

From `C:\Users\KIIT\FactoryShield` (Python 3.13; Node 22.12+):

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dashboard.txt
npm.cmd --prefix dashboard ci
npm.cmd --prefix dashboard run build
.\.venv\Scripts\python.exe -m factoryshield.dashboard_api
```

Open **http://127.0.0.1:8000** and select **Upload CCTV** or drop a video onto
the monitor. Choose **Live Preview** or **Process & Review**. Use the player to
seek, step frames, change playback speed or inspect incident screenshots.
Replay reads immutable stored analysis; it does not regenerate tracking IDs.
Calibration affects new analyses only and remains user-measured, unverified.
The separate **Simulation lab** opens the preserved simulation workflows at
**http://127.0.0.1:8000/?workspace=simulation#monitor**. Its exact synthetic
identities are not neural detections. No automatic downloads or training.
**LOW does not mean safe.** [CCTV guide](cctv-investigation.md),
[legacy simulation guide](phase7-dashboard.md).
Both workspaces use the supplied ForkSight AI identity and a persistent
sun/moon theme switch near Settings. First visits follow the OS preference.
See the [rebrand and playback verification](forksight-rebrand.md) for
screenshots, changed files, theme behavior and regression results. The
internal `factoryshield` Python namespace and existing API contracts remain unchanged.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
npm.cmd --prefix dashboard test
npm.cmd --prefix dashboard run test:theme
```

The core-only setup below remains valid; dashboard dependencies are optional.

## Environment inspected

- Platform: Windows x64; PowerShell 5.1.
- Git: 2.46.0.windows.1; uv: 0.13.6.
- `python` and `pip` were not on PATH, and `py` reported no registered Python.
  `uv python list --only-installed` discovered Python 3.10, 3.12, 3.13, and 3.14.
- Selected interpreter: CPython 3.13.18 (64-bit).
- Installed dependencies: OpenCV 5.1.0 (`opencv-python` distribution 5.1.0.95)
  and NumPy 2.5.5, plus Ultralytics 8.4.250 and psutil 7.2.2 for Phase 2. Ultralytics installs
  PyTorch and its other runtime dependencies. The commands below print the
  OpenCV and NumPy runtime versions.

## Structure and setup decisions

```text
FactoryShield/
|-- src/
|   `-- factoryshield/
|       |-- __init__.py
|       |-- __main__.py
|       |-- cli.py
|       |-- benchmark.py
|       |-- artifacts.py
|       |-- dataset.py
|       |-- detection.py
|       |-- evaluation.py
|       |-- fine_tuning.py
|       |-- metrics.py
|       |-- local_runtime.py
|       |-- training_results.py
|       |-- tracking.py
|       |-- tracking_evaluation.py
|       |-- tracking_scenarios.py
|       |-- tracking_benchmark.py
|       |-- calibration.py
|       |-- virtual_camera.py
|       |-- calibration_experiment.py
|       |-- motion.py
|       |-- motion_scenarios.py
|       |-- motion_experiment.py
|       |-- collision_risk.py
|       |-- collision_scenarios.py
|       |-- collision_experiment.py
|       `-- video_stream.py
|-- tests/
|   |-- test_detection.py
|   |-- test_benchmark.py
|   |-- test_metrics.py
|   |-- test_dataset_preparation.py
|   |-- test_fine_tuning.py
|   `-- test_video_stream.py
|-- scripts/
|   |-- benchmark_models.py
|   |-- prepare_dataset.py
|   |-- train_detector.py
|   |-- evaluate_detector.py
|   |-- import_training_results.py
|   |-- verify_custom_model.py
|   `-- verify_detection.py
|-- docs/                     # Reference/license review and benchmark methodology
|-- configs/                  # Pinned dataset recipe and common fine-tuning parameters
|-- .gitignore
|-- README.md
|-- pyproject.toml
|-- requirements.txt
`-- .venv/                   # Local environment; excluded from Git
```

- **Python 3.13:** uses an interpreter already present on this machine, avoiding
  a system installation or PATH changes. The installed dependencies provide
  compatible Windows wheels, so no native compilation is needed.
- **`.venv`:** isolates project dependencies from other Python projects. It is
  machine-specific and must be recreated rather than committed.
- **`src/factoryshield`:** separates application code from repository files.
  `__init__.py` is intentionally empty. `pyproject.toml` uses setuptools to
  install the package and provide a CLI. An editable install lets source edits
  take effect without reinstalling. Requirements are read from `requirements.txt`
  so dependency versions have one source of truth.
- **`opencv-python`:** provides OpenCV as `cv2`, including video I/O and desktop
  window support useful for future local CCTV experiments. Only one OpenCV
  distribution is installed to avoid conflicting `cv2` packages.
- **NumPy:** provides numerical arrays for future image and geometry work. It
  is an explicit dependency even though OpenCV also depends on it.
- **Exact dependency pins:** `requirements.txt` records the installed versions
  of the five direct dependencies. Transitive dependencies such as PyTorch
  are resolved by pip; this file is not a complete environment lock.
- **YOLO11 nano/small:** selectable pretrained pedestrian baselines, loaded once
  and reused for each frame. CPU inference is the default so a GPU is optional.
  Detection runs only with `--detect`; existing Phase 1 commands still work.
  Model class names, rather than hard-coded class indices, select targets so
  custom forklift weights can use a different class order. Ultralytics is
  imported lazily so capture-only execution does not initialize PyTorch.
- **psutil:** measures native process resident memory, which includes OpenCV and
  PyTorch allocations that Python-only allocation counters would miss.
- **Pillow:** independently decodes dataset images and reads embedded metadata
  during auditing. Metadata absence or photographic appearance does not prove
  that an image came from a physical camera.
- **Detector protocol:** `Detector.detect(frame)` returns a `DetectionResult`
  independent of model-library tensors. `create_detector` currently builds the
  `YOLODetector` adapter; additional backends can implement the same protocol.
  `ObjectDetector` remains an alias for compatibility with earlier code.
- **Git exclusions:** generated Python files, local environments, editor state,
  and local configuration stay out of version control. `data/` and `outputs/`
  are reserved for local footage and artifacts, which can be large or sensitive;
  model weights (`models/` and `*.pt`) are also excluded from Git.
- **Standard-library tests:** `unittest` avoids an additional testing dependency.
  Tests generate temporary videos, so no external footage is required.

## Recreate the environment (PowerShell)

From the repository root, use an installed Python 3.13 interpreter:

```powershell
py -3.13 -m venv .venv
```

If Python is not registered with `py`, as on the inspected machine, use its full
path instead. The interpreter used for this setup was:

```powershell
& "$env:APPDATA\uv\python\cpython-3.13-windows-x86_64-none\python.exe" -m venv .venv
```

Run one of those creation commands, then install the pinned dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e .
```

Commands use the environment's interpreter explicitly so activation and
PowerShell execution-policy changes are unnecessary. Optional activation is
available with `.\.venv\Scripts\Activate.ps1` if your existing policy allows it;
use `deactivate` to leave the activated environment.

## Verify the environment

```powershell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -c "import sys; import cv2; import numpy as np; print('Interpreter:', sys.executable); print('OpenCV:', cv2.__version__); print('NumPy:', np.__version__)"
.\.venv\Scripts\python.exe -m pip check
```

Successful imports verify that both native libraries load in the selected
environment. `pip check` verifies installed dependency compatibility. These
checks do not validate camera access or collision-risk estimation.

## Run Phase 1

After the editable installation above, run from the repository root:

```powershell
# Default webcam (index 0)
.\.venv\Scripts\python.exe -m factoryshield

# Select another webcam
.\.venv\Scripts\python.exe -m factoryshield --camera 1

# Play a local video; quote paths containing spaces
.\.venv\Scripts\python.exe -m factoryshield --video "C:\videos\sample.avi"

# Decode a video without opening a window
.\.venv\Scripts\python.exe -m factoryshield --video "C:\videos\sample.avi" --no-display

# Show CLI options
.\.venv\Scripts\python.exe -m factoryshield --help
```

The installed `.\.venv\Scripts\factoryshield.exe` accepts the same options.
`--camera` and `--video` are mutually exclusive. Press **Q**, **Esc**, close the
window, or press **Ctrl+C** in the terminal to stop. Headless webcam capture runs
until Ctrl+C or a camera failure. Audio is not played.

Frames run as quickly as capture and display permit; file playback is not paced
to the source FPS. **Source FPS** is metadata reported by the capture backend.
**Processing FPS** is average successful frame throughput since the first frame,
measured with a monotonic performance clock. It includes capture and the time
spent by the caller between reads, including overlay/display time. The first
frame shows `warming up` because no inter-frame interval exists yet. Frame
numbers start at 1 and count successfully decoded frames.

## Run Phase 2

Update the environment after pulling Phase 2 changes:

```powershell
.\.venv\Scripts\python.exe -m pip install -e .

# Detect pedestrians from a video, using CPU inference
.\.venv\Scripts\python.exe -m factoryshield --video "C:\videos\sample.avi" --detect --confidence 0.5

# Run detection on the default webcam
.\.venv\Scripts\python.exe -m factoryshield --camera 0 --detect --confidence 0.6

# Run detection without opening a display window
.\.venv\Scripts\python.exe -m factoryshield --video "C:\videos\sample.avi" --detect --no-display

# Use your own model trained on both people and forklifts
.\.venv\Scripts\python.exe -m factoryshield --video "C:\videos\sample.avi" --detect --model "models\factoryshield.pt" --confidence 0.4

# Compare a small model interactively using the same image size
.\.venv\Scripts\python.exe -m factoryshield --video "C:\videos\sample.avi" --detect --model yolo11s --image-size 640

# Request CUDA GPU 0 explicitly (requires CUDA-enabled PyTorch and hardware)
.\.venv\Scripts\python.exe -m factoryshield --camera 0 --detect --model yolo11n --device cuda:0
```

`--confidence` accepts finite values from 0 to 1, inclusive. Higher thresholds
usually reduce false positives while missing more objects. `--device cpu` is
the default; `--device 0`, `--device cuda`, or `--device cuda:0` requests GPU 0
and requires a compatible PyTorch/CUDA installation. Invalid/unavailable devices
fail clearly rather than falling back to CPU. `--image-size` must be a positive
multiple of 32. All models use FP32, IoU 0.7, and at most 300 detections per frame.
GPU operation has not been tested here.

The first detection run downloads the selected `yolo11n.pt` or `yolo11s.pt` from
Ultralytics' official GitHub release. The `yolo11n` and `yolo11s` aliases select
these files. Later runs reuse the local file. Network access is required for
the first download. For offline use, obtain the weights ahead of time and pass
their local path through `--model`. Custom paths must exist; missing custom
weights never silently fall back to the default. No training occurs at runtime.

The detector accepts exact class names `person`, `worker`, or `pedestrian` (shown as
`pedestrian`) and `forklift`, ignoring case and surrounding spaces. Trucks,
cars, and other vehicles are never relabeled as forklifts. Models missing either
target print a limitation; models missing both targets or using a task other
than object detection fail clearly. Your custom checkpoint must actually be
trained and evaluated for the corresponding classes; class names alone do not
establish accuracy.

The display draws every accepted box with its class and confidence (for example,
`pedestrian 0.87`). A frame without detections simply retains the diagnostic
overlay. Inference errors return exit code 1 and release capture/window resources.

**Inference latency** is elapsed wall-clock time for one synchronous prediction,
including preprocessing, model execution, postprocessing, and copying boxes to
CPU memory. CUDA synchronizes before and after prediction, including empty
results, so queued GPU work cannot make timings artificially short. It
excludes model loading, video capture, label drawing, and display. The first
prediction may include model warm-up. The overlay shows milliseconds for the
current frame; the final terminal summary reports the last inference time.

**Processing FPS** remains the Phase 1 read-to-read average. With detection
enabled it includes prior frames' inference, rendering, and display, so it is
separate from inference latency or its reciprocal. It updates on the next
successful read and excludes the final frame's later work. Headless FPS omits
drawing/display overhead and is not a display-performance benchmark. Real-time
throughput depends on the hardware, input resolution, and model; no target FPS
is guaranteed.

**End-to-end FPS** additionally measures completed frames, including the last
frame's read, inference, drawing, and GUI wait. Memory reports process RAM RSS
and sampled peak RSS; CUDA also reports current/peak PyTorch tensor allocations.
These are separate RAM and GPU metrics, not interchangeable total-memory values.
The live overlay uses the previous completed frame's FPS/memory sample. The
underlying Phase 1 `VideoStream` and its processing FPS are preserved.

## Benchmark-driven model selection

```powershell
.\.venv\Scripts\python.exe scripts/benchmark_models.py --models yolo11n yolo11s --devices cpu --max-frames 100 --warmup 5 --repeats 3
```

This writes `outputs/benchmarks/results.json` using local deterministic footage,
fresh worker processes, warm-up exclusion, raw samples, latency mean/median/p95,
end-to-end FPS, memory, artifact hashes, and runtime/configuration metadata.
Missing pretrained weights require explicit `--allow-download` in the benchmark.
Use `--video` for local footage, `--devices cpu cuda:0` for hardware comparisons,
or pass custom paths to `--models`. No training or dataset download is performed.

See [benchmark methodology and commands](benchmarking.md) for exact timing
boundaries and reproducibility limits, and the
[reference architecture and license review](reference-review.md) for what
we learned from AisleGuard, VIGIL, and warehouse-safety-detection. No reference
code was copied; their licensing gaps and Ultralytics' AGPL dependency terms
are documented there. Speed alone does not establish accuracy or safety.

The [local CPU results](benchmark-results.md) record three independent
30-frame repeats per model: YOLO11n reached 8.6–8.8 end-to-end FPS and YOLO11s
3.0–3.1 FPS with one CPU thread. These are controlled synthetic measurements,
not deployment FPS or accuracy claims. CUDA acceleration was unavailable to the
installed stack; the later audit identifies an integrated AMD GPU.

Model references: [YOLO11 model documentation](https://docs.ultralytics.com/models/yolo11/),
[prediction API](https://docs.ultralytics.com/modes/predict/), and
[COCO class list](https://docs.ultralytics.com/datasets/detect/coco/).

Missing or unsupported metadata is reported as `unavailable`; camera frame
count is always unavailable because a live stream has no fixed length.
Resolution is updated from each decoded frame. Missing paths, unreadable files,
camera open failures, camera read failures, and premature file termination
produce an error and exit code 1. Normal file end and Q/Esc/window exit return
0; Ctrl+C returns 130. Captures and display windows are released on exit.

OpenCV reports a failed read for both EOF and decoding failures. If a known frame
count has not been reached, the stream reports premature termination. When no
frame count is available, a failed read after valid frames is treated as EOF;
the backend cannot reliably distinguish the cause. A file with no readable
frames always raises an error. Incorrect frame-count metadata may also cause
a premature-termination error.

## Phase 2B: custom detection preparation

The [dataset comparison and resource estimates](dataset-comparison.md)
select the **November 2026 Construction-PPE release** for the initial audited
baseline. The archive is approximately **618 MiB**; it contains people and
forklifts, but mixes human-collected/generated imagery. The approved archive is
now downloaded and fully audited: **991 person-positive images, 247 forklift-positive,
239 containing both**. All 1,000 images, including all 200 validation images,
have **unverified real/generated provenance**. The newer platform release and
older PPE schemas are intentionally not substituted. See the
[measured dataset audit](dataset-audit-2026-12-20.md) for counts, defects,
hardware, annotated previews, and revised CPU-only training estimates.

Budget roughly **10 GiB free disk**, **16–32 GiB RAM**, and, for planned FP32
training, an **8 GiB CUDA GPU for nano / 12 GiB for small**. GPU training budgets
of approximately **1–3 hours / 2–6 hours** are estimates, not measurements.
Current PyTorch is CPU-only; the generic GPU budgets above do not apply to this
machine's integrated AMD GPU. Download/audit is complete; **training has not
started** and remains a separate approval. A certified two-class train/val/test
dataset remains blocked on provenance, scene grouping and label review.

```powershell
# Repeat the audit against the already extracted, pinned source; never trains
.\.venv\Scripts\python.exe scripts/audit_dataset.py

# Inference-only hardware timing and explicitly unmeasured CPU training estimates
.\.venv\Scripts\python.exe scripts/benchmark_audit_hardware.py
```

Open `outputs/dataset_audit/previews/index.html` for annotated samples, or
`outputs/dataset_audit/previews/random_preview.jpg` for the seeded random grid.
All previews display **origin UNKNOWN**. The audit preserves source files and
any existing `provenance_review.csv`; generated reports/previews are refreshed.
Use `--extract` only for the first extraction of the already downloaded archive;
it refuses to overwrite existing source files.

These commands only print plans:

```powershell
.\.venv\Scripts\python.exe scripts/train_detector.py --model yolo11n
.\.venv\Scripts\python.exe scripts/train_detector.py --model yolo11s
.\.venv\Scripts\python.exe scripts/evaluate_detector.py --weights models/not-yet-trained.pt
```

See the [preparation workflow and architectural decisions](custom-detection-preparation.md)
for post-approval commands. The local importer requires the pinned archive,
explicit scene/provenance review, and valid YOLO annotations. It creates only
`0: person` and `1: forklift`, removes pixel-exact duplicates, groups near copies
and related scenes, and keeps generated/mixed groups out of real-only validation
and test. Training/evaluation defaults are plan-only; actual execution requires
`--execute` and an intact, reviewed local dataset. Evaluation is prepared for
precision, recall, mAP50, mAP50-95, per-class results, and separate warmed-up
inference latency. That preparation phase did not claim trained accuracy;
received baseline metrics are now documented separately in Phase 2F.

## Phase 2D: dataset quality improvement

The [quality-improvement report](dataset-quality-improvement.md) records
visual screening of **all 94 flagged crops and 46 stratified images**, unapplied
decimal clipping proposals, forklift size/visibility/lighting analysis, semantic
review candidates, leakage rules and inactive augmentation/sampling proposals.
This is assistant visual screening, **not independent expert annotation signoff**.
The original archive, images and labels remain unchanged.

```powershell
# Already generated; use a fresh output name for another review version
.\.venv\Scripts\python.exe scripts/review_dataset_quality.py --output outputs/quality_review_v2
```

Current evidence: `outputs/quality_review/previews/index.html`,
`outputs/quality_review/reviewed_flags.csv`, and
`reviews/phase2d_visual_review.json`. The [supplementary-source research](supplementary-data-research.md)
checks publisher licenses and identifies real-footage candidates without
downloading them. `configs/evaluation_cohorts.json` includes the eight local
forklift-only diagnostics and explicitly records that verified empty-warehouse
and independent real test cohorts are still missing. Unknown images are not
relabeled as real or moved into test.

Open `notebooks/factoryshield_yolo11n_colab.ipynb` in Colab for the prepared
YOLO11n GPU workflow. Installation, staging, training and export are disabled by
default. It requires a reviewed two-class dataset, local approved weights,
explicit quality/training approvals and a CUDA GPU. At Phase 2D preparation time
no training, additional large dataset download or actual Colab GPU execution
had occurred; the later user-supplied baseline export is recorded in Phase 2F.

## Phase 2E: preliminary YOLO11n baseline

The separate dataset at `data/baseline/factoryshield_yolo11n_v1` contains **799
train / 197 validation images**, with **0: person / 1: forklift**. All 94 verified
numerical border corrections are applied only to derivative labels and logged;
four unresolved images are quarantined. Raw data is unchanged. This deliberately
preliminary profile does not bypass or satisfy the older strict real-only gates:
origin and scene independence remain unverified, and no independent test exists.

Open **`notebooks/factoryshield_phase2e_baseline_colab.ipynb`** and follow the
[step-by-step GPU guide](phase2e-colab-guide.md). Manually upload
`outputs/colab/factoryshield_phase2e_bundle.zip`; its `.zip.sha256` sidecar pins
the exact bundle. It includes the separate dataset, local pretrained nano
checkpoint, runtime, recipe and notices. No data is uploaded automatically.

The notebook prepares **30 epochs, 640px, seed 42, batch 4, CUDA only**,
training-only augmentation, automatic best/last/periodic checkpoints, and
post-run per-class metrics, confusion matrix, train/val loss curves and best.pt
export. Defaults perform no training. At the end of preparation no training run
or trained weights existed locally. The user's subsequently supplied GPU
results are now imported and analyzed in Phase 2F below; no CPU training ran.

```powershell
.\.venv\Scripts\python.exe scripts/prepare_baseline.py validate
```

## Phase 2F: imported custom model

Verified all 16 files from `C:\Users\KIIT\Downloads\factoryshield_phase2e_results.zip`
against the retained dataset/recipe and checkpoint hashes. Extracted evidence is
in `outputs/phase2f/results`; the integrated weights are
`models/factoryshield_phase2e_best.pt` (both paths are Git-ignored).

| Class | Precision | Recall | mAP50 | mAP50-95 |
| --- | ---: | ---: | ---: | ---: |
| Person | 94.16% | 88.30% | 93.29% | 76.97% |
| Forklift | 79.65% | 79.37% | 81.16% | 59.29% |

These are exported publisher-validation metrics, **not independent test results**
or measurements at CLI confidence 0.5. Provenance and scene independence remain
unverified. The confidence-0.001 confusion matrix contains many unmatched
candidates; see the [full analysis, loss curves, preview and limitations](phase2f-results.md).

Local CPU benchmark: **80.98 ms mean inference / 11.61 end-to-end FPS**, Ryzen 7
8840HS, four threads, FP32, 640px, batch 1, three isolated 44-frame runs on a
seeded validation-image slideshow plus synthetic blanks. This is not continuous
CCTV, sustained 25/30 FPS, webcam or GUI validation.

```powershell
$env:YOLO_CONFIG_DIR = (Resolve-Path outputs/phase2f/ultralytics_config).Path
$env:YOLO_OFFLINE = 'true'
.\.venv\Scripts\python.exe -m factoryshield --video "C:\videos\warehouse.mp4" --detect --model models/factoryshield_phase2e_best.pt --device cpu --confidence 0.5 --image-size 640

# Actual locally verified headless example; no window is opened.
.\.venv\Scripts\python.exe -m factoryshield --video outputs/phase2f/diagnostics/validation_slideshow.avi --detect --model models/factoryshield_phase2e_best.pt --device cpu --confidence 0.5 --no-display
```

The default `yolo11n`/`yolo11s` COCO presets remain unchanged and do not detect
forklifts. Explicit custom weights reuse the existing detector interface and
Phase 1 capture pipeline. Phase 2F did not add tracking; Phase 3 below now adds
it separately. Collision prediction remains unimplemented.

## Phase 3: multi-object tracking

Interchangeable **ByteTrack / BoT-SORT** adapters consume existing detector
outputs without changing capture or detection. IDs stay class-aware; measured
box-center histories have timestamps and bounded trails. Short misses retain
IDs, long gaps expire them. No unobserved boxes, world coordinates or future
trajectories are produced. BoT-SORT ReID and camera-motion compensation are off.

```powershell
.\.venv\Scripts\python.exe -m factoryshield --video "C:\videos\warehouse.mp4" --track --tracker bytetrack --model models/factoryshield_phase2e_best.pt --confidence 0.1 --device cpu --track-log outputs/tracks.jsonl

# Identical detection-input replay; no YOLO weights required.
.\.venv\Scripts\python.exe scripts/benchmark_trackers.py --output outputs/phase3/my_tracking_run
```

`--track` implies detection and defaults its candidate floor to 0.1; plain
`--detect` still defaults to 0.5. Switch `--tracker botsort` to compare adapters.
Tune retention/history with `--track-buffer` / `--trail-length`; use
`--no-display` for headless playback. Log files are new-only JSONL.

Measured results (three isolated repeats per tracker):

| Workload | ByteTrack | BoT-SORT, no ReID/GMC |
| --- | --- | --- |
| Exact-GT geometric scenarios, 500 frames | 95.74% IDF1; 1 switch; 91 fragments | Same |
| Tracking-only mean latency, geometric scenarios | 1.436 ms | 1.231 ms |
| Downloaded **synthetic** warehouse, actual fixed YOLO detections | 35.54% IDF1; 0 switches; 7 fragments | Same |
| Tracking-only mean latency, warehouse cache | 0.675 ms | 0.745 ms |
| Full CPU decode + detection + tracking + rendering | 15.23 FPS | 15.27 FPS |

**Important failure:** warehouse-person IDF1 is 50.49%, forklift IDF1 **0%**;
small/occluded forklift candidates never reach the shared new-track threshold.
Zero switches does not mean good recall. Synthetic geometry is not a substitute
for detector-conditioned warehouse evaluation or real footage.

ByteTrack remains the **provisional default**: equal measured identity quality,
slightly lower warehouse update latency and simpler scope; overall CPU FPS is
effectively tied. BoT-SORT is faster on the geometric mixture, so this is not a
universal ranking. Neither fixes the detector bottleneck or achieves 30 FPS here.

User-approved downloads include a bounded NVIDIA synthetic warehouse sample and
MOT17's annotation/detection packet for future use. Licenses/provenance are
separate; **no real-world tracking metrics are available or claimed**. See
[dataset inventory](tracking-datasets.md) and
[complete decisions, per-class metrics, trails, timing boundaries and commands](phase3-tracking.md).
Raw datasets and trained weights are unchanged; no training or upload occurs.

## Phase 3.1: bounded diagnostic experiment

Completed an offline 640/960px confidence-threshold diagnostic using existing
NVIDIA synthetic footage and the Phase 3 detection cache. The 48 calibration
configurations compare both trackers, four detector floors and three tracker
profiles. Choices are frozen before scoring a separate temporal window;
independent scenes and real-world tracking metrics remain unavailable.

CPU pipeline results: **15.45 FPS** for 640px baseline ByteTrack, **14.99 FPS**
for the calibration-selected 640px BoT-SORT profile and **9.44 FPS** at 960px.
**Forklift recall and IDF1 remain zero** at both sizes. Low-confidence forklift
candidates are false positives at IoU .5, not recovered forklifts. Higher
resolution helps persons in evaluation but can create false forklift tracks.
Retain the conservative 640px research default; no tested setting is suitable
for forklift safety monitoring. Production defaults and previous results remain
unchanged; there was no download, retraining or new runtime phase.

```powershell
# Requires existing local footage, annotations, custom weights and Phase 3 cache.
# Choose a new output directory: old evidence is never overwritten.
.\.venv\Scripts\python.exe scripts/diagnose_phase3_1.py --output outputs/phase3_1_repeat
```

See [Phase 3.1 decisions, per-class metrics, threshold comparisons, timing
boundaries and limitations](phase3_1-diagnostics.md). Original evidence is
under `outputs/phase3_1/`; the run is bounded to 900 new accuracy-inference
frames and 720 timed frames plus warmups, with no evaluation-driven retuning.

## Phase 4: virtual calibration and homography

A standalone synthetic 12×18m warehouse floor and fixed pinhole camera provide
known metric GT. OpenCV fits a guarded image/floor homography from 12 marks;
160 **different** floor points validate metre estimates at 20°/40°/60° elevations
and 0/1/3px calibration/contact noise. No existing detector/tracker is modified
or assigned a synthetic calibration.

```powershell
.\.venv\Scripts\python.exe scripts/calibrate_virtual_warehouse.py
# Repeat in a NEW directory to preserve previous evidence.
.\.venv\Scripts\python.exe scripts/calibrate_virtual_warehouse.py --output outputs/phase4_repeat --trials 20 --seed 42
```

The completed experiment saves `outputs/phase4/report.json`, `report.md`,
`perspective.png` and `birds_eye.png`. At 40° with 1px calibration and contact
noise, accepted estimates have **7.11cm RMSE** (3144/3200 requests accepted).
Invalid/uncalibrated, wrong-camera/resolution, unconfirmed-plane and unsupported
metric requests are rejected. Poor 3px-noise calibration mostly fails the gates,
not silently converted into metres. This is ideal synthetic validation, **not
physical camera accuracy**. No velocity or collision prediction is added.

See [geometry, API, measured results, rejection rules, function purposes and
limitations](phase4-calibration.md).

## Phase 5: motion estimation and trajectory prediction

A separate calibrated per-object module compares actual-time finite differences
with 1s sliding-window least squares. It estimates velocity, speed and direction,
then predicts constant-velocity positions at **0.5, 1, 2 and 3 seconds**. Measured
history and forecasts remain separate. It explicitly handles stationary objects,
short occlusion/coasting, stale data, long-gap resets and irregular timestamps;
unreliable/unavailable results include reasons rather than fictitious zero speed.

```powershell
.\.venv\Scripts\python.exe scripts/estimate_synthetic_motion.py --output outputs/phase5_repeat --repeats 10 --seed 42
```

Final evidence and trajectory previews are in `outputs/phase5_final/`. The run
covers **10,746 synthetic query frames** over seven scenarios. With 1px noisy
regular straight-motion contacts, common-sample velocity RMSE is **.6541m/s FD
vs .0516m/s LS**; 3s endpoint RMSE is **1.9857m vs .1791m**. LS reduces noise but
lags manoeuvres and still makes stationary mistakes. No physical accuracy or
real CCTV speed is claimed. Capture, detection, tracking, calibration and prior
benchmarks are unchanged; no collision risk or alerts are added.

See [API, quality states, per-horizon metrics, assumptions and limitations](phase5-motion.md).

## Phase 6: experimental mathematical collision risk

A separate calibrated forklift/pedestrian pair engine computes relative motion,
bounded TCA, minimum separation and experimental TTC with configurable circular
footprints. Explicit position/velocity error bounds expand possible footprints
over time. Levels are LOW, CAUTION, HIGH and **UNKNOWN**; missing/unreliable,
stale, uncalibrated or unsupported inputs never become LOW. LOW is not safe.

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_collision_risk.py --output outputs/phase6_repeat --config configs/phase6-risk.json --repeats 10 --seed 42
```

Final results/conflict previews are in `outputs/phase6_final/`. The independent
synthetic GT oracle validates **7,381 pair queries** across eleven scenarios,
including crossings, near misses, occlusion and unforeseen turns. The noisy
integration run has **175 missed conflict frames**, **1568 false-warning frames**
and **10 missed initial-overlap events** during motion warm-up. Conditional
true-positive warning lead averages 2.809s; it is not continuous protection or
a guaranteed response time. All thresholds/footprints remain experimental.

All previous modules/benchmarks are unchanged. No automatic braking, physical
control, notification service, training or downloads are added. See
[mathematics, UNKNOWN contract, scoring, assumptions and failures](phase6-collision-risk.md).

## Function guide

Each function also has a short docstring explaining its purpose.

| Function | Purpose |
| --- | --- |
| `VideoStream.__init__` | Validate the source, open capture, and extract metadata. |
| `VideoStream._positive_property` | Convert missing, zero, negative, or nonfinite metadata to `None`. |
| `VideoStream.read` | Decode the next frame, update resolution/frame number/FPS, and handle EOF or failure. |
| `VideoStream.release` | Close capture safely, including repeated cleanup calls. |
| `VideoStream.__enter__` | Supply the stream to a `with` block. |
| `VideoStream.__exit__` | Release capture when leaving that block, even on exceptions. |
| `draw_overlay` | Draw diagnostic text on a copy, preserving the original frame. |
| `load_model` | Lazily import Ultralytics and load the model checkpoint. |
| `Detector.detect` | Define the common frame-to-result contract for any backend. |
| `resolve_model` | Expand nano/small model aliases without changing custom paths. |
| `resolve_device` | Validate CPU/CUDA selection and reject unavailable GPU requests. |
| `create_detector` | Build a detector behind the shared protocol. |
| `YOLODetector.__init__` | Validate settings/model type and discover explicit target classes. |
| `YOLODetector._synchronize` | Wait for CUDA before and after timed prediction. |
| `YOLODetector.detect` | Run one-frame inference, measure latency, and filter/clip detections. |
| `draw_detections` | Draw all accepted boxes, labels, and scores on a copy. |
| `build_parser` | Define CLI options and help text. |
| `cli.main` | Run capture/detection/display, handle user exit and errors, and close windows. |
| `verify_detection.main` | Create temporary footage, exercise real inference/rendering, and run the headless CLI. |

`__main__.py` calls `main` for `python -m factoryshield` and propagates its exit
code to the terminal. Capture lives in its own module so later research code
can consume frames without depending on the display loop.

## Tests and verification

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Video tests create a temporary 320 x 240 MJPEG AVI containing 12 frames at 10 FPS,
then delete it afterward. Tests verify real file decoding, metadata, frame
counts, EOF, invalid files, cleanup, controlled-clock processing FPS, overlay
rendering, and headless CLI execution. Webcam failure tests use mocks only.
Each test method's docstring describes its individual check; `setUp` creates
the synthetic input and registers automatic temporary-directory cleanup.

Detection unit tests use a fake model and require no network or model weights.
They test zero/multiple objects, confidence/class filtering, coordinate clipping,
invalid frames, unavailable model classes, model/inference failures, latency,
and drawing without modifying captured frames. The CLI tests also exercise
detection on synthetic video with a fake model and verify cleanup on failure.
These tests verify behavior, not neural-network accuracy.

For a separate real-model smoke check:

```powershell
# Generate six temporary blank frames and exercise real inference plus the CLI
.\.venv\Scripts\python.exe scripts/verify_detection.py

# Optionally repeat a local image in the temporary video instead
.\.venv\Scripts\python.exe scripts/verify_detection.py --image "C:\images\pedestrians.jpg"
```

Benchmark/metric functions have docstrings and are explained in the
[benchmark function guide](benchmarking.md#function-guide). Unit tests cover
presets, custom classes, CUDA routing/failures/synchronization through mocks,
completed-frame timing, memory semantics, warm-up exclusion, frame budgets,
process isolation, and report failures without downloading models.

The smoke script runs actual YOLO inference, reports per-frame detections/latency,
checks drawing shape, and cleans up its temporary video. Blank frames exercise
the empty-scene path; use representative labeled footage for accuracy evaluation.
The optional image is local and is not downloaded by this script.

Verified in this environment: all **222 unit tests passed**, and `pip check`
reported no broken requirements. Real YOLO11 nano CPU inference and headless CLI
execution completed on six temporary blank frames (zero detections) and six
frames made by repeating the public
[Ultralytics bus sample](https://raw.githubusercontent.com/ultralytics/assets/main/im/bus.jpg)
at 640 x 480 (3–4 pedestrian detections per frame at confidence 0.5). This is a
smoke check, not an industrial accuracy or sustained-throughput benchmark.
Those earlier checks used COCO weights. Phase 2F additionally verifies actual
custom person/forklift CPU inference and headless playback; GPU, physical webcam
and interactive-window testing were not performed locally. Its 16 new importer
tests use fake weights and require no downloads.

Physical webcam capture and interactive display require a desktop session and
available camera permissions. Automated headless and overlay-rendering checks
do not establish that physical webcam capture or interactive window behavior
works on a particular machine.
