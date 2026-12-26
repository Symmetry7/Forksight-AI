<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="dashboard/public/assets/brand/logos/ForkSight-AI-Horizontal-On-Dark.svg">
    <img src="dashboard/public/assets/brand/logos/ForkSight-AI-Horizontal-On-Light.svg" alt="ForkSight AI" width="340">
  </picture>
</p>

<h1 align="center">Industrial CCTV analysis with traceable evidence</h1>

<p align="center">
  Analyze recorded warehouse footage, follow worker and forklift tracks, and inspect each experimental risk estimate against its source frame.
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#what-it-does">Features</a> ·
  <a href="#warehouse-reference-gallery">Gallery</a> ·
  <a href="#research-status">Research status</a> ·
  <a href="docs/README.md">Documentation</a> ·
  <a href="https://symmetry7.github.io/Forksight-AI/">Project guide</a>
</p>

![Application capture showing worker tracks and an UNKNOWN assessment](docs/assets/screenshots/cctv-analysis.png)

The image is a real application capture. A visible forklift was **missed by the detector**, so the assessment is **UNKNOWN**. [Image attribution](docs/assets/README.md).

> [!CAUTION]
> **Research use only.** ForkSight AI has no validated industrial safety performance. Missing detections, calibration, or reliable observations must never be treated as safe. It does not control vehicles or brakes.

## Quick start

**Requirements:** Python 3.13+, Node.js 22.12+, a supported OpenCV video codec, and an authorized copy of the exact V1 two-class checkpoint. The application and project guide are different: GitHub Pages is static; inference runs on your computer.

```powershell
git clone https://github.com/Symmetry7/Forksight-AI.git
cd Forksight-AI
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-dashboard.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
npm.cmd --prefix dashboard ci
npm.cmd --prefix dashboard run build
```

Place the V1 checkpoint at `models/factoryshield_phase2e_best.pt`. Its SHA-256 must match the pinned value in [`configs/model_registry.json`](configs/model_registry.json). We do not publish weights, private footage, datasets, or analysis archives. A generic COCO model lacks the forklift class and cannot replace this checkpoint. See [model preparation](docs/phase2e-colab-guide.md) and [local integration](docs/phase2f-results.md).

```powershell
.\.venv\Scripts\python.exe -m factoryshield.dashboard_api --port 8000
```

Open **http://127.0.0.1:8000**, upload a video, then choose **Live Preview** (progressive analysis of the recording) or **Process & Review**. Add floor calibration only when you have measured references. Review incidents and export evidence from the completed session.

On macOS/Linux, use `python3.13`, `.venv/bin/python`, and `npm` in place of the Windows commands. [Full setup guide](https://symmetry7.github.io/Forksight-AI/getting-started.html).

## What it does

| Stage | What you can inspect |
| --- | --- |
| **Ingest** | Local drag-and-drop upload, full-video decode checks, timestamps, metadata, and bounded storage. |
| **Detect & track** | Custom YOLO11n person/forklift detections, ByteTrack or BoT-SORT identities, confidence labels, and observed trails. |
| **Measure** | User-measured floor calibration, separation, relative motion, time to closest approach, and circular-footprint time to contact. |
| **Investigate** | Frame-accurate replay, incident navigation, evidence screenshots, and JSON/CSV exports without rerunning inference. |
| **Experiment** | A separate simulation lab with synthetic ground truth, clearly separated from real CCTV evidence. |

```text
Recorded video → decode & timestamp → detect → track → calibrate & estimate motion
                                                       ↓
                         stored frames ← experimental pair-risk assessment
                                                       ↓
                                            incidents & evidence exports
```

Risk levels are **LOW / CAUTION / HIGH / UNKNOWN**. UNKNOWN is used when the evidence does not support a measured assessment. The React dashboard displays stored FastAPI/CV results; playback never invents detections or recalculates tracker IDs. [Architecture](docs/cctv-architecture.md) · [CCTV walkthrough](docs/cctv-investigation.md).

## Warehouse reference gallery

Warehouse views illustrating the setting for forklift–worker investigation.
These user-supplied references are separate from the ForkSight AI application capture above;
their annotations are not outputs or validated results from this project.

<p align="center">
  <img src="docs/assets/references/warehouse-overview.jpg" alt="Elevated warehouse view showing a forklift carrying a pallet and people between stacked goods" width="960">
  <br>
  <sub>Aisles, occlusion and shared working space — the context behind the investigation workflow.</sub>
</p>

<table>
  <tr>
    <td width="50%" align="center"><img src="docs/assets/references/warehouse-annotated.jpg" alt="User-supplied reference with pre-existing red and green boxes around people and a forklift" width="460"></td>
    <td width="50%" align="center"><img src="docs/assets/references/warehouse-zones-intenseye.jpg" alt="Intenseye-watermarked reference showing pre-existing person pose outlines and colored warehouse zones" width="460"></td>
  </tr>
  <tr>
    <td align="center"><strong>Objects in a shared aisle</strong><br><sub>Supplied bounding-box illustration.</sub></td>
    <td align="center"><strong>People and vehicle zones</strong><br><sub>Third-party illustration; Intenseye watermark retained.</sub></td>
  </tr>
</table>

[Image sources and publication scope](docs/assets/README.md#user-supplied-warehouse-references).

## Research status

| Area | Current evidence |
| --- | --- |
| **V1 production default** | Frozen, hash-pinned two-class YOLO11n checkpoint; the 22 December 2026 reproduction matched cached predictions and timestamps on two development clips. |
| **V2 candidate** | Dataset research, annotation gates, training recipe, and evaluation scripts exist. No verified V2 training corpus or trained V2 checkpoint exists; the selector keeps V2 unavailable. |
| **Real-world accuracy** | The supplied-footage study decoded 40 videos / 5,346 frames, but real clips lack independent exhaustive boxes and track identities. Real precision, recall, tracking, and collision accuracy remain unknown. |
| **Synthetic tracking** | Eight text-free scenarios support detector-versus-tracker diagnostics, not real-world performance claims. |

Start with the [V2 status and reproduction guide](docs/v2/final-comparison.md), then the [baseline audit](docs/v2/baseline-audit.md), [dataset research](docs/v2/dataset-research.md), [dataset quality gates](docs/v2/dataset-quality.md), [tracking comparison](docs/v2/tracking-results.md), and [performance measurements](docs/v2/performance-results.md). The earlier [supplied-footage results](docs/supplied-cctv-results.md) document observed misses and limitations.

Training or promoting V2 requires complete human-reviewed person/forklift labels, verified capture groups, and an independent real test source. The proposed Warehouse Safety sample has not been downloaded because anonymous export requires a credential. No cloud upload or training is started by this repository.

## Verify the implementation

Run these from the repository root after installing dependencies:

```powershell
$env:PYTHONPATH='src'
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
npm.cmd --prefix dashboard test
npm.cmd --prefix dashboard run build
```

Last verification: 26 December 2026; commands and results are recorded in
[progress.md](progress.md). CI runs the full backend suite, frontend unit tests,
production build, publication checks and static site build. Backend fixtures do
not require private weights or footage; the real tracker adapters require the
pinned Ultralytics/LAP dependencies. These checks cover software behavior and
data gates; they do not certify detector accuracy or safety.

Playwright workflows remain manual: `npm.cmd --prefix dashboard run test:cctv`
and `test:theme` need a live loopback server, authorized local weights and video
fixtures. `test:publication` needs the built static guide served on port 8088.
Generated reports and private captures remain under ignored `outputs/`.

Run the dashboard from this source checkout with an editable install and a
built `dashboard/dist`; a wheel does not bundle the model registry or frontend.
[requirements.lock.txt](requirements.lock.txt) captures the exact tested Windows
Python 3.13 environment, including `torch==2.16.0`. It is a version snapshot,
not a portable hash-locked resolver output; Linux CI installs the pinned direct
requirements and resolves platform-specific transitive dependencies.

The root `yolo11n.pt` / `yolo11s.pt` files, if present, are legacy CLI/benchmark
aliases. Uploaded-video analysis and the legacy video lab both use the
hash-registered custom checkpoint. These local files are not removed by setup.
See [configuration roles](configs/README.md) for archival research plans.

## Interface

| Light | Dark |
| --- | --- |
| ![Light settings view](docs/assets/screenshots/settings-light.png) | ![Dark settings view](docs/assets/screenshots/settings-dark.png) |

The monitor keeps tracks, pair measurements, and incident history beside the video. Theme preference follows the OS on first visit and persists without restarting analysis. [Design system](DESIGN.md).

## Explore the repository

| Path | Contents |
| --- | --- |
| `dashboard/` | React monitoring and investigation interface |
| `src/factoryshield/` | FastAPI, video processing, tracking, risk, and research modules |
| `configs/` | Model registry, taxonomy, and experiment settings |
| `scripts/` and `notebooks/` | Audits, dataset preparation, evaluation, and optional GPU training workflow |
| `tests/` | Backend, CV integration, and mathematical scenario tests |
| `docs/` and `site/` | Technical documentation and static project guide |

For a guided tour, use the [documentation index](docs/README.md). For implementation details, see [tracking](docs/phase3-tracking.md), [calibration](docs/phase4-calibration.md), [motion](docs/phase5-motion.md), and the [experimental risk engine](docs/phase6-collision-risk.md).

## Licensing and attribution

Original project code and project-authored documentation are licensed for **noncommercial research only** under the [ForkSight AI Research-Only Noncommercial License](LICENSE.md). This is a restricted, source-available license, not an OSI-approved open-source license. Dependencies, weights, datasets, screenshots, and brand assets retain their own terms. Review Ultralytics' terms before redistribution or commercial use. See [third-party notices](THIRD_PARTY_NOTICES.md), [image credits](docs/assets/README.md), and the [brand asset manifest](dashboard/public/assets/brand/asset-manifest.json).

**ForkSight AI is an investigation and research tool. UNKNOWN is not safe.**

Redistribution and commercial use require legal review of the unresolved
[license compatibility note](THIRD_PARTY_NOTICES.md#license-compatibility-note).
