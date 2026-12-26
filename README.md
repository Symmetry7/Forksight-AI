<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="dashboard/public/assets/brand/logos/ForkSight-AI-Horizontal-On-Dark.svg">
    <img src="dashboard/public/assets/brand/logos/ForkSight-AI-Horizontal-On-Light.svg" alt="ForkSight AI" width="340">
  </picture>
</p>

<h1 align="center">Industrial CCTV. Inspectable evidence.</h1>

<p align="center">A noncommercial research workstation for industrial detection, anonymous tracking and conditional worker–hazard prediction.</p>

<p align="center"><a href="#quick-start">Install</a> · <a href="#actual-demonstrations">Demonstrations</a> · <a href="#architecture">Architecture</a> · <a href="#model-and-measured-results">Results</a> · <a href="docs/README.md">Technical documentation</a></p>

![Working ForkSight AI investigation view on a real NVIDIA warehouse camera](docs/assets/screenshots/industrial-investigation.png)

Actual application capture: the V1 model labels this handling vehicle as **forklift** and misses a visible person. Motion and collision estimates remain **UNKNOWN** without measured calibration. Counts are model observations, not ground truth. [Image sources and modifications](docs/assets/README.md).

> [!CAUTION]
> **Experimental research, not a safety controller.** Missing detections, stale tracks or unverified geometry do not establish safety. This system does not control vehicles or brakes. UNKNOWN is not safe.

## Problem and scope

Workers, vehicles and transported materials share industrial space. CCTV can reveal encounters, but small equipment, occlusion, domain shift and unstable identities make dependable interpretation difficult. ForkSight AI connects each estimate to its timestamp, track history, assumptions and evidence frame instead of presenting an unsupported accident probability.

The objective is broader industrial scene understanding while retaining the original calibrated mathematical pipeline. **Infrastructure supports eleven canonical categories; the available trained V1 checkpoint still detects only person and forklift.** No expanded-class model or new accuracy improvement is claimed.

## Actual demonstrations

Two real, publisher-identified NVIDIA Warehouse_026 cameras were each processed in full: **3,600 frames / 120 seconds**, with no frame skipping. The cameras are synchronized views; the montage is explicitly edited, not an uninterrupted two-minute recording. Track identity is session-local, not cross-camera identity.

| Local deliverable | Format | Contents |
| --- | --- | --- |
| `outputs/demonstrations/final-2026-12-26/ForkSight-AI-technical-demo.mp4` | 142 s · 1920×1080 · H.264 | Both complete camera views, real tracks/confidence/counts, timeline, provenance and working dashboard recording |
| `outputs/demonstrations/final-2026-12-26/ForkSight-AI-social-demo.mp4` | 54.97 s · 1920×1080 · H.264 | Selected genuine encounters, tracking and dashboard investigation, research closing card |
| `outputs/demonstrations/final-2026-12-26/annotated-real-cctv.mp4` | 120 s · 1920×1080 | Complete annotated multi-view footage |

These files are **local, not published**; media and datasets stay outside ordinary Git history. All source audio is removed. Detected head regions are blurred in exported CCTV copies; missed detections can leave regions unblurred. Publisher attribution appears in the video. No supported HIGH/CAUTION event occurred: all 3,600 frame assessments remained UNKNOWN because measured calibration was unavailable. Collision graphics were not manufactured for the launch edit.

## What it does

| Capability | Implemented behavior |
| --- | --- |
| Recorded CCTV analysis | Validated uploads, multiple retained sessions, one background CPU worker, progress/ETA, cancellation and bounded local storage |
| Detection | Hash-registered model and explicit class-name mapping; no generic car/truck-to-forklift relabeling |
| Tracking | Class-isolated ByteTrack/BoT-SORT association, confirmation, lost/expired lifecycle, observed trails and anonymous IDs |
| Scene changes | Conservative cut detection resets tracks/motion and invalidates calibration; no identity bridging across suspected cuts |
| Counting | Visible workers/assets by class; cumulative confirmed track IDs separately; confirmed moving assets, zone workers and active risk pairs |
| Investigation | Exact-frame original/analyzed views, selectable object pairs, worker risk summaries, incidents, snapshots and JSON/CSV export |
| Geometry | Measured homography, supported floor coordinates, velocity/uncertainty, TCA, circular-footprint TTC and swept zone contact |
| Interface | CCTV-first workstation, measured-zone editor, conditional floor map, model information, light/dark themes |

Cumulative IDs are **not unique people or machines**: ID switches and occlusion can inflate totals. Lost tracks are not counted as visible. Motion unknown is not stationary. No facial recognition or worker profiling is performed.

### Industrial taxonomy

Supported canonical labels: `pedestrian`, `forklift`, `pallet_truck`, `industrial_vehicle`, `heavy_machinery`, `pallet`, `loaded_pallet`, `material_load`, `container`, `suspended_load`, `crane_hook`. Training manifests use `person` for the worker class.

An ordinary pallet is not automatically hazardous machinery. Ground-asset interactions require category-appropriate configured footprints. Suspended loads/hooks remain unmeasured ground hazards unless represented by an explicitly configured exclusion zone; monocular images do not establish load height or physical mass. Fixed machinery, overhead exclusions, crossings and obstructed pathways use measured convex zones rather than invented detector classes.

## Architecture

```mermaid
flowchart LR
    U[Recorded CCTV upload] --> V[Bounded full decode and timestamp validation]
    V --> J[Background analysis session]
    M[Hash-pinned model registry] --> D[YOLO inference / explicit taxonomy]
    J --> D --> T[Class-aware ByteTrack or BoT-SORT]
    T --> C[Observed counts and track lifecycle]
    T --> G[Measured floor homography and motion]
    Z[Confirmed floor zones / asset footprints] --> R[Worker-hazard mathematics]
    G --> R
    Q[Camera-cut detection] --> T
    Q --> G
    C --> A[(Immutable frame and incident archive)]
    R --> A
    A --> API[FastAPI]
    API --> UI[React CCTV investigation / evidence / exports]
    A --> E[Actual annotated MP4 and measured benchmarks]
```

The existing `src/factoryshield` package and API routes remain intact; no cosmetic backend/frontend move breaks imports. The detector, tracker, motion and risk stages are shared between dashboard analysis and demonstration production. [Detailed architecture](docs/cctv-architecture.md).

## Mathematical methodology

Image bottom-centres are assumed floor contacts only after explicit user confirmation. A measured homography maps contacts into its supported ground-plane region. Timestamped causal observations estimate velocities; missing, stale, outside-support or inconsistent observations propagate UNKNOWN.

For relative position **r** and velocity **v**, closest approach uses `t* = clamp(-(r·v)/(v·v), 0, horizon)`. Footprint TTC solves the first intersection of relative motion and configured circular footprints; temporal uncertainty expands the contact envelope. Convex-zone entry tests swept worker discs against edges and vertices over a configurable **1.5–5 s** horizon. No arbitrary collision probabilities are produced.

LOW / CAUTION / HIGH / UNKNOWN are conditional geometric results, not accident likelihoods. HIGH requires supported geometry; any unresolved pair can keep the scene UNKNOWN. Overhead exclusion polygons describe configured floor restrictions, not reconstructed three-dimensional crane trajectories. [Risk assumptions](docs/phase6-collision-risk.md) · [Calibration](docs/phase4-calibration.md) · [Motion](docs/phase5-motion.md).

## Data and training

| Source | Verified local status | Limitation |
| --- | --- | --- |
| Preserved V1 corpus | 799 training / 197 validation images; person/forklift labels | Historical validation-selected split, not independent factory CCTV evaluation |
| LOCO, publisher CC0 | 5,593 real logistics images acquired; pinned COCO file has 5,097 image records and 151,428 boxes; all referenced images uniquely resolved, zero invalid box bounds | 496 archive images absent from COCO; no person category; quarantine retained pending completeness and capture-group review |
| NVIDIA PhysicalAI SmartSpaces, CC BY 4.0 | Real Warehouse_026 cameras 0000/0001 used for demonstration; real Warehouse_027 inspected separately | Most other publisher scenes are synthetic; real test ground truth is withheld |
| Mendeley safe/unsafe behaviors, CC BY 4.0 | Existing authorized development clips retained | No exhaustive independently reviewed boxes/identities |
| MOCS / other candidates | Publisher access and licensing investigated | Access/review conditions unresolved; no mirror-license assumptions |

LOCO has 598 forklift and 2,827 pallet-truck boxes in the acquired pinned annotations, not thousands of forklift examples. Its walking-camera views are not fixed CCTV. Do not treat unannotated people or the 496 unmatched images as negative training examples. Original archives, COCO labels and checkpoints are preserved.

Dataset preparation accepts an explicit supported class subset, exhaustive human review and verified source/facility/camera/sequence groups. Duplicate-connected groups stay together across train/validation/test. Existing CVAT proposal/import tooling accelerates review, but pseudo-labels are not ground truth. Hard negatives and small/occluded equipment require targeted human adjudication. [Dataset research](docs/v2/dataset-research.md) · [Quality gates](docs/v2/dataset-quality.md).

### Reproducible GPU workflow

CUDA was unavailable on this machine; **no expanded training run was executed**. No complete reviewed expanded corpus or authorized cloud GPU was available. The existing workflow supports trusted local YOLO or RT-DETR transfer weights, 640/960/1280 inputs, a two-epoch pilot, deterministic training, early stopping, resumable checkpoints and actual validation export. Choose a model only after matched independent measurement.

```powershell
$env:PYTHONPATH='src'
.\.venv\Scripts\python.exe scripts/prepare_v2_dataset.py --manifest data/reviewed/source-manifest.json --output datasets/industrial-reviewed
.\.venv\Scripts\python.exe -m factoryshield.research_training --dataset datasets/industrial-reviewed --weights models/trusted-transfer.pt --output outputs/training/pilot --architecture yolo --image-size 960 --smoke
# On an authorized CUDA runtime, add --execute to run the reviewed pilot.
# After reviewing the pilot, use a fresh output directory without --smoke for training.
```

The manifest/weights paths above are required user-prepared inputs, not bundled files. Use `--architecture rtdetr` with compatible trusted RT-DETR weights. CPU training is deliberately refused. Keep all useful checkpoints; model promotion requires a hash-registered artifact, class contract and evaluation evidence. Existing [Colab guide](docs/phase2e-colab-guide.md) and [V2 reproduction guide](docs/v2/final-comparison.md) preserve earlier commands and results.

## Model and measured results

**Historical V1 validation**, unchanged; precision/recall are the exported maximum-F1 operating-point summaries, not accuracy at a specified deployment threshold:

| Class | Validation boxes | Precision | Recall | mAP50 | mAP50–95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Person | 470 | 94.16% | 88.30% | 93.29% | 76.97% |
| Forklift | 63 | 79.65% | 79.37% | 81.16% | 59.29% |

| Candidate | Evidence / deployment status |
| --- | --- |
| Custom YOLO11n V1 | Available two-class default; original checkpoint retained |
| V1 FP32 ONNX export | Existing 58-frame prediction-parity check passed; CPU median 40.41 ms vs PyTorch 52.65 ms at four threads; experimental, not the dashboard default |
| Larger YOLO / RT-DETR | Training families configurable; no industrial-trained comparison checkpoint or new accuracy result |
| Expanded V2 | Unavailable until reviewed training and independent evaluation; selector does not fabricate readiness |

Forklift failure factors include only 274 training boxes, small/distant targets, occlusion, diverse handling equipment and source-domain mismatch. V1 still misses people/equipment and fragments IDs in the new real cameras. Real precision/recall, small-object recall, confusion matrices, HOTA/IDF1 and collision accuracy cannot be computed without verified ground truth. [Preserved V1 report](docs/phase2f-results.md) · [Tracking evaluation](docs/v2/tracking-results.md).

### Performance

Fresh alternating 173-frame runs on identical footage and fresh archives, four CPU threads, including model initialization, decode, tracking, risk and persistence:

| Pipeline | Runs: elapsed / end-to-end FPS | Progress writes |
| --- | --- | --- |
| Frozen pre-expansion job | 24.010 s / 7.205; 24.025 s / 7.201 | 175 each |
| Expanded current job | 23.990 s / 7.211; 23.752 s / 7.284 | 82 / 81 |

All frame tracks matched exactly, all 173 frames per run were retained and UNKNOWN. Write throttling reduces progress persistence while adding industrial analysis; the tiny throughput difference is **not a meaningful demonstrated speedup**. Shared current detector/store dependencies were used for both jobs. Long-camera pre-throttle runs measured 9.23 and 2.89 FPS under differing workload/archive conditions and are not a controlled optimization comparison. Inference latency is not end-to-end FPS. [Detailed measurements and reproduction](docs/v2/performance-results.md).

## Quick start

Requirements: Python 3.13+, Node.js 22.12+, a working OpenCV video codec and an authorized exact V1 checkpoint. GitHub Pages is only the static guide; inference runs locally.

```powershell
git clone https://github.com/Symmetry7/Forksight-AI.git
cd Forksight-AI
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-dashboard.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
npm.cmd --prefix dashboard ci
npm.cmd --prefix dashboard run build
.\.venv\Scripts\python.exe -m factoryshield.dashboard_api --port 8000
```

Place `models/factoryshield_phase2e_best.pt` matching [the registry](configs/model_registry.json). Weights are not redistributed. Generic COCO weights cannot supply a forklift class. Open **http://127.0.0.1:8000**, upload CCTV and select Live Preview or Process & Review. Floor calibration requires actual measured references. The measured-zone editor accepts bounded convex polygons; calibration, zone and footprint changes apply only to new sessions. Reports and evidence are exported from retained analysis rather than rerunning inference.

On macOS/Linux use `python3.13`, `.venv/bin/python` and `npm`. This is a source-checkout application; wheels do not bundle the frontend or model registry. [Dependency snapshot](requirements.lock.txt) records the tested Windows environment, not a portable hash lock.

### Real-footage acquisition and full analysis

```powershell
$env:PYTHONPATH='src'
.\.venv\Scripts\python.exe scripts/download_tracking_sample.py --help
.\.venv\Scripts\python.exe scripts/process_industrial_demo.py --sources data/public_tracking/nvidia_real026/Warehouse_026_Camera_0000.mp4 data/public_tracking/nvidia_real026_camera1/Warehouse_026_Camera_0001.mp4 --output outputs/demonstrations/new-run
.\.venv\Scripts\python.exe -m pip install "imageio-ffmpeg==0.6.0"
```

The downloader's `--real-scene 026` and `--camera 0000` / `0001` modes pin publisher revisions, verify video hashes and retain the license/card. Select fresh output directories. `dashboard/tests/industrial-demo.mjs` records the actual running archive; `scripts/produce_industrial_videos.py --help` explains manifest, dashboard-recording and logo inputs. [Execution record](progress.md).

## Repository

```text
ForkSight-AI/
├── src/factoryshield/       # detection, tracking, calibration, motion, risk, API, video
├── dashboard/src/          # React CCTV workstation and separate simulation lab
├── configs/                # registry and research configuration
├── scripts/                # acquisition, review, training, evaluation and video production
├── tests/                  # API, numerical, tracking and data-integrity regression tests
├── notebooks/              # existing research notebooks
├── docs/                   # architecture, historical experiments and current evidence
├── site/                   # static project guide, not inference hosting
├── models/ · data/         # local preserved artifacts, Git-ignored
└── outputs/                # local benchmarks, evaluations and demonstrations, Git-ignored
```

## Verify

```powershell
$env:PYTHONPATH='src'
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
npm.cmd --prefix dashboard test
npm.cmd --prefix dashboard run build
```

Tests exercise software behavior, not industrial safety certification. Manual browser suites `test:cctv`, `test:theme`, `test:browser` and `test:publication` need their documented loopback servers/fixtures. CI runs the complete backend suite, frontend tests, production build and static publication checks. [Current verification](progress.md) · [Original validation](docs/cctv-validation.md).

## Warehouse reference gallery

The three user-supplied illustrations are **not outputs or validated results from this project**. They remain separate from the working application capture.

<p align="center"><img src="docs/assets/references/warehouse-overview.jpg" alt="User-supplied elevated warehouse view with a loaded forklift and workers" width="960"></p>
<table><tr><td width="50%"><img src="docs/assets/references/warehouse-annotated.jpg" alt="User reference with pre-existing red and green boxes" width="460"></td><td width="50%"><img src="docs/assets/references/warehouse-zones-intenseye.jpg" alt="User reference with pre-existing pose and zone annotations; Intenseye watermark retained" width="460"></td></tr></table>

[Reference-image attribution and publication scope](docs/assets/README.md#user-supplied-warehouse-references). No affiliation with the illustrated vendor is implied.

## Limitations and next research

- Complete the LOCO/person completeness review and facility/camera-safe splits; retain independent test footage outside training.
- Run authorized CUDA pilots and compare trained detectors, resolution, hard negatives and per-class recall before model selection.
- Annotate real identities to measure occlusion recovery, ID switches, HOTA/IDF1 and cumulative-count error; no real ReID/cross-camera identity claim.
- Independently measure camera geometry, asset footprints and event outcomes before assessing predictive risk quality.
- Profile longer matched workloads; evaluate ONNX/quantization without silently dropping difficult frames.
- Review privacy and licensing before sharing media or deploying beyond a local research workstation. Flash/illumination changes can trigger conservative cut resets; undetected viewpoint drift remains a limitation.

## References and licensing

Source review covered actual implementations in [Construction-Hazard-Detection](https://github.com/yihong1120/Construction-Hazard-Detection), [Jatinh0409 safety monitoring](https://github.com/Jatinh0409/Construction-Site-Safety-Monitoring-System-using-Computer-Vision), [Supervision](https://github.com/roboflow/supervision), [nisha572 safety detection](https://github.com/nisha572/ai-construction-safety-detection), [ByteTrack](https://github.com/ifzhang/ByteTrack), [BoT-SORT](https://github.com/NirAharon/BoT-SORT), [OC-SORT](https://github.com/noahcao/OC_SORT) and [Norfair](https://github.com/tryolabs/norfair). Existing Ultralytics ByteTrack/BoT-SORT adapters and OpenCV are reused; reviewed codebases were not blindly copied or executed. [Commit-pinned source/license comparison](docs/reference-review.md).

Data acknowledgments: [LOCO — Mayershofer and colleagues, CC0](https://github.com/tum-fml/loco); [NVIDIA PhysicalAI SmartSpaces, CC BY 4.0](https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces); [Önal and Dandıl safe/unsafe behaviors, CC BY 4.0](https://data.mendeley.com/datasets/xjmtb22pff/1). Publisher attribution is not endorsement or independent privacy clearance.

Original code/documentation use the [research-only noncommercial license](LICENSE.md), a source-available restriction, not an OSI-approved license. Dependencies, weights and media retain their own terms. Ultralytics AGPL/commercial terms and the project's original-code restrictions require qualified compatibility review before redistribution. Existing required [third-party notices](THIRD_PARTY_NOTICES.md) are preserved; no additional notices document was created. [Brand manifest](dashboard/public/assets/brand/asset-manifest.json).

**UNKNOWN is not safe. Evidence comes before claims.**
