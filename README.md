<picture>
  <source media="(prefers-color-scheme: dark)" srcset="dashboard/public/assets/brand/logos/ForkSight-AI-Horizontal-On-Dark.svg">
  <img src="dashboard/public/assets/brand/logos/ForkSight-AI-Horizontal-On-Light.svg" alt="ForkSight AI" width="320">
</picture>

# Industrial CCTV analysis. Traceable incident evidence.

Upload warehouse footage, inspect workers and forklifts, follow persistent tracks, and investigate experimental conflict estimates against the exact video frame that produced them.

[Get started](#quick-start) · [Documentation](docs/README.md) · [Architecture](docs/cctv-architecture.md) · [Research results](docs/supplied-cctv-results.md) · [Project site](https://symmetry7.github.io/Forksight-AI/)

![ForkSight AI analyzing user-supplied factory CCTV: four worker tracks, no tracked forklift, and an explicitly UNKNOWN assessment](docs/assets/screenshots/cctv-analysis.png)

**An actual application capture, not a mockup.** The forklift visible in this frame was **not detected**. ForkSight AI consequently reports **UNKNOWN**, not a successful collision assessment. Footage attribution is recorded in [image credits](docs/assets/README.md).

> **Research use only.** Industrial safety performance has not been validated. Missing calibration, unreliable observations and undetected objects must never be interpreted as safe. No automatic braking or physical vehicle control is implemented.

## What you can do

| Workflow | Implementation |
| --- | --- |
| **Upload CCTV** | Native picker or drag-and-drop; OpenCV integrity checks, decoded metadata and bounded local storage. |
| **Choose how to process** | Progressive **Live Preview** of recorded footage, or a cancellable **Process & Review** background job. Recorded footage is never called a live camera. |
| **Inspect detections and tracks** | Custom YOLO11n integration, class-aware ByteTrack/BoT-SORT IDs, confidence labels and observed trails. |
| **Review exact evidence** | Stored frame/results replay, scrubbing, frame steps, speed, fullscreen and incident timestamp navigation—without rerunning the tracker. |
| **Calibrate the floor** | Four measured reference corners and explicit assumptions; no metre-based estimates from uncalibrated pixels. |
| **Investigate conflicts** | Available separation, relative velocity, TCA, circular-footprint TTC and evidence quality; LOW / CAUTION / HIGH / UNKNOWN. |
| **Export findings** | Persistent incident history, evidence screenshots and JSON/CSV exports with source/session context. |
| **Explore simulations** | A separate simulation lab with exact synthetic ground truth, never presented as detector-generated identities. |

### One pipeline, separate evidence stages

```text
Uploaded video → OpenCV → YOLO detection → Class-aware tracking
                                              ↓
                              Measured floor calibration
                                              ↓
                              Velocity + trajectory baseline
                                              ↓
                              Experimental pair-risk engine
                                              ↓
                        Stored frames · Incidents · Evidence exports
```

The React frontend consumes the existing FastAPI/CV pipeline; it does not invent detections, distances, risk scores or accident probabilities. Replay reads immutable analysis records.

## Quick start

**Prerequisites:** Python **3.13+**, Node.js **22.12+**, and a supported OpenCV video codec. The tested local setup uses Python 3.13 and Node 22. Start from a terminal in the cloned repository.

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

**Bring your own authorized custom model.** The locally trained weights, source videos, datasets and analysis archives are deliberately **not distributed in this repository**. Put compatible two-class weights at:

```text
models/factoryshield_phase2e_best.pt
```

The model must expose pedestrian/person and forklift classes. A generic COCO YOLO model has **no forklift class**; cars and trucks are not renamed as forklifts. See [model preparation](docs/phase2e-colab-guide.md), [local integration](docs/phase2f-results.md) and [setup details](https://symmetry7.github.io/Forksight-AI/getting-started.html).

```powershell
.\.venv\Scripts\python.exe -m factoryshield.dashboard_api --port 8000
```

Open **http://127.0.0.1:8000**, select **Upload CCTV**, then choose **Live Preview** or **Process & Review**. Use **Calibration** only when you have measured floor references. Open **Incident history** to inspect screenshots and export evidence.

On macOS/Linux, replace `py -3.13` with `python3.13`, `.venv\Scripts\python.exe` with `.venv/bin/python`, and `npm.cmd` with `npm`.

**GitHub Pages hosts the project guide—not the analyzer.** Static hosting cannot run FastAPI, OpenCV or model inference. The application runs locally. Internal package names remain `factoryshield` for compatibility; the product name is **ForkSight AI**.

## A focused workspace, in either theme

The CCTV monitor remains the primary surface. The right panel holds tracked objects, selected-pair measurements and incident history. The sun/moon control persists your preference, follows the OS on first visit and does not restart analysis.

| Light theme · analysis settings | Dark theme · analysis settings |
| --- | --- |
| ![Light ForkSight AI settings with configurable tracker, inference size and thresholds](docs/assets/screenshots/settings-light.png) | ![Dark ForkSight AI settings with the same controls and safety bounds](docs/assets/screenshots/settings-dark.png) |

Original supplied vector artwork and official orange/ink/paper colors are used unchanged. See [design system](DESIGN.md) and [functional rebrand verification](docs/forksight-rebrand.md).

## Validation, without overstating it

Latest local verification, **22 December 2026**:

| Check | Recorded result |
| --- | --- |
| Backend regression suite | **259 passing tests**, including 5 publication checks |
| Frontend unit tests | **16 passing tests** |
| CCTV browser workflows | **13 passing checks**, including actual local model execution |
| Separate simulation browser workflows | **12 passing checks** |
| Theme and playback | Both themes at 1920×1080, 1366×768 and mobile; matched image/assessment replay, persistence and active-job theme switching |

These are **implementation checks, not detector accuracy or industrial safety certification**. Local reports and full-resolution QA captures are generated under ignored `outputs/`; selected publishable screenshots live under `docs/assets/`.

The supplied footage test decoded **40 videos / 5,346 frames**. Real clips lack independent object-level ground truth, so real-world precision/recall and collision accuracy are unavailable. Forklift misses and false positives remain documented. Synthetic clips are not independent proof of real-world performance. [Read the full results and limitations →](docs/supplied-cctv-results.md)

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
npm.cmd --prefix dashboard test
npm.cmd --prefix dashboard run build
```

With the local server, authorized model and required local fixtures available:

```powershell
npm.cmd --prefix dashboard run test:theme
npm.cmd --prefix dashboard run test:cctv
npm.cmd --prefix dashboard run test:browser
```

The theme suite is read-only against existing completed archives. The other browser suites create their own test runs and require local footage; do not run them during someone else's active investigation. They are not assumed to work from a source-only clone without those inputs.

## Project map

```text
dashboard/           React monitoring and investigation interface
src/factoryshield/   FastAPI, capture, detection, tracking and research engines
configs/             Reproducible experiment and preparation settings
scripts/             Audits, benchmarks, evaluation and preparation commands
notebooks/           GPU training preparation; no automatic training
tests/               Backend, CV integration and mathematical scenario tests
docs/                Setup, architecture, experimental results and limitations
site/                Static GitHub Pages project guide
```

### Go deeper

- **Use the application:** [CCTV walkthrough](docs/cctv-investigation.md) · [Documentation index](docs/README.md)
- **Understand the system:** [Architecture and reference review](docs/cctv-architecture.md) · [Tracking](docs/phase3-tracking.md) · [Calibration](docs/phase4-calibration.md)
- **Understand the mathematics:** [Motion estimation](docs/phase5-motion.md) · [Experimental risk engine](docs/phase6-collision-risk.md)
- **Reproduce research:** [Model benchmark guide](docs/benchmarking.md) · [Phase 2F results](docs/phase2f-results.md) · [Dataset audit](docs/dataset-audit-2026-12-20.md)
- **Follow development:** [Detailed implementation history](docs/implementation-history.md) · [GitHub publication notes](docs/github-publication.md)

## Licensing and attribution

No project-wide open-source license has been selected yet; public availability alone is not a reuse grant. Dependencies, model weights, datasets, screenshots and supplied brand assets retain their own terms. In particular, review Ultralytics' licensing before distribution or commercial use. See [third-party notices](THIRD_PARTY_NOTICES.md), [image credits](docs/assets/README.md) and the [brand asset manifest](dashboard/public/assets/brand/asset-manifest.json).

**ForkSight AI is an investigation and research tool—not a validated industrial safety system. UNKNOWN is not safe.**
