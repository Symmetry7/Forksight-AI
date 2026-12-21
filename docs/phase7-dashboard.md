# Phase 7: integrated research dashboard

> Preserved simulation/lab interface. Open
> **http://127.0.0.1:8000/?workspace=simulation#monitor** for this guide.
> The root URL now opens the [CCTV investigation application](cctv-investigation.md).

**Local research prototype, not a safety system. LOW does not mean safe.**
There is no braking, vehicle connection, external warning notification, training,
dataset download or automatic upload. Existing Phase 1–6 implementation files are
preserved. The dashboard is a composition layer, not a replacement pipeline.

## Install and start

Run in PowerShell from `C:\Users\KIIT\FactoryShield`:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dashboard.txt
npm.cmd --prefix dashboard ci
npm.cmd --prefix dashboard run build
.\.venv\Scripts\python.exe -m factoryshield.dashboard_api
```

Open **http://127.0.0.1:8000/?workspace=simulation#monitor**. The server binds loopback only. Stop it with
Ctrl+C. For a different free port use `--port 8001`. Rebuild the frontend after
changing its source; restart the server if the initial build was missing.
Node 22.12+ (tested 22.23.4) or compatible Node 20.19+ is required by the pinned
Vite build. Python uses this project's existing 3.13 virtual environment.
Core CLI users need only the original `requirements.txt`; web dependencies are
kept separate. React, Vite and fonts are pinned by `dashboard/package-lock.json`.
Fonts are served locally; no external font CDN is required at runtime.

For frontend development, run the API in one terminal and this in another:

```powershell
npm.cmd --prefix dashboard run dev
```

Open the URL Vite prints (normally http://127.0.0.1:5173). Its `/api` proxy keeps
requests same-origin. This is a single-user local tool, **not authenticated or
supported for public/LAN exposure**. Do not use multiple Uvicorn workers: each
would own a different session. All tabs share one active session; starting a run
in another tab replaces it.

## Five-minute demonstration

The current reference-led frontend places source selection/playback in the
header and configuration in **Settings**. See [current UI guide](frontend-redesign.md).
The original pipeline mathematics and limitations below are unchanged.

1. **Crossing:** select Warehouse simulation in the header. In Settings choose
   `crossing`, 0 px noise, virtual calibration enabled, seed 42. Click **Apply
   and start new run**. The first 0.3 s is UNKNOWN while
   least-squares velocity warms up. With defaults, the risk changes to CAUTION
   then HIGH as the two simulated objects approach. Speeds are about 0.6 m/s.
2. **Read the map:** amber is forklift, blue is person. Solid trails are measured
   contacts, dashed lines are forecasts; circles are configured footprints.
   Small dots represent +0.5, +1, +2 and +3 s with horizon tooltips. Expand
   **Object observations and pair analysis**, then
   **Forecast coordinates** for every horizon. The redesigned map places floor
   **x** on the horizontal axis and floor **y** on the vertical axis, both in
   metres with a uniform scale. A marked conflict circle is the predicted
   midpoint of a possible conflict, not a measured impact location.
3. **Inspect the evidence:** object IDs `S-F1` and `S-P1` are exact scenario
   identities. They are **not detector/tracker outputs**. Read speed, current
   centre separation, horizon-clipped TCA, minimum predicted centre separation,
   nominal TTC and uncertainty-envelope TTC in the tables. `No contact ≤3 s`
   differs from `Unavailable`; neither implies indefinite safety.
4. **Pause:** risk becomes UNKNOWN and forecasts disappear. Trails are retained
   as an explicitly historical snapshot. Resume requires a newly processed
   frame. **Stop** also makes the current result UNKNOWN. Runs end at 6 s / 61
   frames; they do not silently loop or keep an old LOW result live.
5. **Occlusion:** select `occluded_crossing`, then start a new run. The person
   is missing from 3.0 to 4.2 s. Its identity/history remain, but current speed
   and forecasts are withheld and risk is UNKNOWN. Reappearance resets motion
   history after the long gap and requires another warm-up.
6. **Stationary and near misses:** run `stationary_clear` for true zero speed
   and LOW under the model. Try `parallel`, `diverging`, `approaching`,
   `stationary_target`, `near_miss`, `close_near_miss`, `unexpected_turn` and
   `existing_overlap`. Turns can invalidate a straight-line prediction; initial
   overlap can be UNKNOWN during warm-up. These failures are not hidden.
7. **Noise/uncertainty:** try 1 px contact noise and another camera elevation.
   The seed makes observations reproducible. Advanced controls change assumed
   position/velocity bounds, radii, HIGH threshold and caution margin. Bounds
   exceeding the existing engine's supported limits yield UNKNOWN. These are
   experimental hypotheses, not calibrated probabilities or safety distances.
8. **Missing calibration:** uncheck **Use virtual calibration** and start a new
   run. All metric positions, speeds, forecasts and pair geometry are withheld.
   The source still renders, but the metric map is unavailable and risk UNKNOWN.
9. **Events:** inspect risk/session-state transitions, then explicitly click
   **Export JSON** before starting another run. The last 250 transitions live
   in memory and reset per session; there is no persistent alarm service.
10. **Disconnection:** stop the API or block network requests. The browser marks
    the result UNKNOWN and removes forecasts rather than retaining a safe label.
    Restart/reconnect the API and wait for fresh evidence.

Settings apply **only on Start new run**, not retroactively to the current
session. The active scenario/source is shown above the views. Exported events
include capture seconds, UTC wall time, session ID, mode, source/scenario,
provenance, level, reasons and complete available pair geometry. They are
experimental transition records, not a continuous frame-by-frame safety audit.

## Video and persistent tracking

Select **Video**, an available source, ByteTrack or BoT-SORT, confidence and
640/960 px, then **Start new run**. The app uses only the existing
`models/factoryshield_phase2e_best.pt`. Missing weights produce a visible error;
there is no fallback that downloads a different model. `T-...` IDs come from the
selected class-isolated tracker and persist only within that session. Boxes
include class and confidence; measured pixel-centre trails remain in the video.
No cars or trucks are relabelled as forklifts.

The catalog includes the already downloaded NVIDIA warehouse020 cameras when
present. Those are **publisher-generated synthetic footage**, not verified real
CCTV. To add a local clip without changing code, place it at
`data/dashboard/demo.mp4` and restart the API; its provenance is explicitly
unverified. No footage is uploaded. Arbitrary API filesystem paths, URLs, RTSP
sources and remote weights are intentionally not accepted. **Webcam** is optional
and opens only after an explicit run; physical webcam testing was **not** done.

Video detections and tracker outputs are in pixels. No verified calibration,
floor contact or uncertainty bounds exist for those sources. Therefore the video
map, metric positions, speeds, predictions, TCA and TTC are **unavailable** and risk
is **UNKNOWN**, even if boxes look convincing. The virtual homography is never
borrowed for video. Synthetic mode proves mathematical composition, not real
detector accuracy or full-stack industrial collision performance.

The original standalone CLI is unchanged:

```powershell
.\.venv\Scripts\python.exe -m factoryshield --video data/public_tracking/nvidia_warehouse020/Camera_0000.mp4 --detect --model models/factoryshield_phase2e_best.pt --confidence 0.1 --image-size 640 --device cpu --track --tracker bytetrack
```

## Architecture and decisions

| Layer | Responsibility and reason |
|---|---|
| `dashboard_pipeline.py` | Own one source and compose existing modules. `VideoStream` → detector → tracker → draw → JPEG for video; virtual camera → homography → motion → risk for simulation. Neither branch invents evidence available only to the other. |
| `dashboard_service.py` | One worker owns capture/model lifetime; HTTP polling never advances frames. Only the latest JPEG/snapshot and 250 transitions are retained, avoiding a growing frame backlog. New sessions reset IDs, histories, events and preview. |
| `dashboard_api.py` | Typed, bounded FastAPI controls and read-only evidence endpoints; same-origin mutations and trusted local host checks. Built React files share the API origin, avoiding another deployment service. |
| `dashboard/src` | Small React components and an SVG metric diagram, not a heavy dashboard/chart framework. Four-Hz polling is enough for research inspection; browser requests do not launch another inference. Source generation guards reject stale in-flight responses after controls. |

Simulation uses actual Phase 4 pixel-to-metre projection and Phase 5 causal
sliding-window least squares, **not oracle velocities**. Noise is added to floor
contact pixels; predictions are never inserted as observations. Exact scenario
IDs keep this view about motion/risk, while actual tracker adapters remain in
video mode. The renderer itself is explicitly schematic, not an image detector.
Only finite, supported homographies and known synthetic contacts are accepted.

The existing Phase 6 `CollisionRiskEngine` owns the mathematics and thresholds;
the dashboard does not duplicate TCA/TTC equations. It evaluates supplied
forklift/person pairs with configured circular footprints and error bounds.
Missing/unreliable/stale inputs never become safe. Phase 6 quality gates are
unchanged, including maximum observation age 0.25 s, accepted position bound
0.5 m and velocity bound 0.75 m/s. A backend publication stall over 1.5 s and a
browser receipt gap over 1.8 s are **additional presentation guards**, not
physical-camera latency guarantees. Paused/ended/stopped/error states clear
current forecasts and numeric pair risk, keeping historical trails labelled.

The preview endpoint serves the newest frame for a session, not an archive of
the frame number in its cache-busting URL. JPEG, metadata and table updates are
not frame-synchronized across independent HTTP requests. Do not use this UI to
measure exact warning timing. Files use source frame/FPS time; a webcam would use
arrival time, not a verified exposure timestamp. All frames are processed in
order; slower-than-source playback does **not** drop frames to claim real time.
There is no seek/scrub control or cross-session identity claim.

Backend FPS includes pacing and paused wall time, starting after initialization;
it excludes browser rendering/network. Processing FPS is cumulative completed
pipeline capacity including capture, inference, tracking, risk gating, drawing,
JPEG and sampled RAM but excluding pacing and HTTP. Inference latency is the
existing detector's synchronous pre/post-processing + model timing. Simulation
inference latency is **absent**, not zero. RAM is process RSS / MiB, not a device
memory budget or OS peak. Initial load/warm-up and contention affect FPS; short
samples do not establish sustained capacity.

### Measured CPU smoke results

On this Ryzen 7 8840HS machine, with the local custom YOLO11n at 640 px,
confidence 0.1, four CPU threads, camera 0, five warm-up frames then the same
30 measured frames (6–35):

| Adapter | Pipeline FPS, no pacing/HTTP/browser | Median inference | p95 inference | Process RSS |
|---|---:|---:|---:|---:|
| ByteTrack | 14.57 | 54.42 ms | 64.35 ms | 449.53 MiB |
| BoT-SORT | 14.19 | 59.16 ms | 60.81 ms | 448.44 MiB |

These short, separately executed pipeline samples are not a tracker accuracy
comparison, sustained throughput benchmark or identical cached-detection test.
Model/hardware variance dominates their small difference. The existing
ByteTrack default is preserved, not newly validated by this sample. Both runs
remain UNKNOWN and observe one person track in these frames; they establish no
forklift detection success. Model and source SHA-256 are stored with each run.
The browser run separately measured about 11 backend FPS at its capture point,
while the automated browser/full test suite was also active; it is not an
isolated model benchmark. The first exploratory CPU result is preserved too.

## Verification and reproducible measurements

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_dashboard.py -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m pip check
npm.cmd --prefix dashboard test
npm.cmd --prefix dashboard run build
# With API running; uses existing Edge headlessly, never opens a webcam:
npm.cmd --prefix dashboard run test:browser
# Choose NEW output paths; old benchmark results are never overwritten:
.\.venv\Scripts\python.exe scripts/verify_phase7.py --frames 30 --tracker bytetrack --output outputs/phase7_repeat/bytetrack.json
.\.venv\Scripts\python.exe scripts/verify_phase7.py --frames 30 --tracker botsort --output outputs/phase7_repeat/botsort.json
```

Unit/integration tests generate a tiny video, inject model-free detections and
exercise both installed real tracker adapters; **no model downloads** are required.
The real-adapter check runs in an isolated child process because importing
Ultralytics patches global image-loading functions. This prevents its optional
codec auto-install path from affecting unrelated corrupt-image audit tests.
API tests cover warm-up, occlusion, calibration gates, deterministic noise,
unreliable bounds, empty evidence, source isolation, stale state, resource
cleanup, bounded events and rejected unsafe requests. Frontend tests check
missing-value/TTC semantics and disconnected/frozen evidence. Browser checks use
actual local weights and downloaded video, alongside the real synthetic modules,
desktop/mobile layouts and a deliberately blocked network. Browser testing
requires installed Microsoft Edge; no browser is downloaded automatically.

Evidence is saved under `outputs/phase7/` (ignored local artifacts): full test
log, browser report/screenshots, bounded CPU benchmarks and preservation hashes.
No physical webcam, GPU or real warehouse safety testing is claimed.

Verified in this environment: **239 Python tests passed** (17 new dashboard
tests), **6 frontend tests passed**, production build succeeded, and all twelve
headless Edge browser checks passed with no page errors. `pip check` and Python
compilation passed. SHA-256 comparison confirms all **32 pre-existing Python
implementation modules are unchanged**. These checks establish software
integration and presentation behavior, not real-world safety performance.

## Existing validation limitations

- Real-world ground-truth tracking, calibrated motion and collision-risk metrics
  remain unavailable. Independent test data and image provenance verification
  for training remain unavailable.
- Phase 3.1 diagnostic windows had **zero forklift recall and zero forklift
  IDF1**, with shelving false positives. The model label does not establish that
  a forklift is actually present. See `phase3_1-diagnostics.md`.
- Phase 6 noisy synthetic runs recorded **175 missed-conflict frames** (115 LOW,
  60 UNKNOWN) and **1,568 false-warning frames**. Assumed uncertainty bounds were
  violated on **12.4%** of current-input checks. These are diagnostics, not
  calibrated coverage probabilities or guarantees.
- All 50 prospective synthetic contact events had at least one timely warning,
  but 10 had **no warning at the last precontact query**; 10 initial-overlap
  events were missed during warm-up. The conditional mean lead time of 2.809 s
  is not continuous protection or guaranteed response time.
- Constant velocity lags turns; circles omit forks/loads/orientation. Missing
  undetected objects cannot be recovered by the risk engine or this dashboard.
- CPU performance is not end-to-end real-camera safety latency. The browser
  is an inspection tool and may skip visual updates even though the worker
  processes every frame.

## Visual design and licenses

The user-requested frontend redesign uses a warm off-white / white industrial
monitor with compact navigation and a camera-left / floor-map-right workspace.
It preserves solid observed versus dashed predicted paths, readable tables,
visible provenance and the experimental safety notice. No reference photo or
example telemetry is substituted for real backend evidence.
See `DESIGN.md` for the built tokens. No code was copied from reference detection
repositories for this phase. React is MIT, Vite is MIT, FastAPI is MIT, Uvicorn
is BSD-3-Clause, HTTPX is BSD-3-Clause, Playwright is Apache-2.0, Inter is
OFL-1.1. Existing Ultralytics use and its AGPL/commercial licensing remain as
documented in prior phases; dashboard integration does not remove those duties.
Styling workflow adapted from [Unslop by Damir Sokolovsky](https://github.com/heydamir/unslop),
CC BY 4.0; skill attribution is retained. Impeccable is installed project-locally.
