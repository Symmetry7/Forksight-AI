# ForkSight AI frontend redesign

> Legacy simulation workspace. The primary CCTV investigation application is
> documented in [the current guide](cctv-investigation.md). This page records
> the earlier off-white simulation redesign, not the current root URL.
> The subsequent [ForkSight AI rebrand](forksight-rebrand.md) adds both themes
> to the preserved simulation workflows and replaces both design documents.

This is the implemented React interface, not a mockup. The user's supplied
industrial-monitoring screenshot guides the layout, palette and density. Its
warehouse photograph, example detections, shelving layout, metrics and events
are **not** application data. All FastAPI and CV/mathematical modules remain
unchanged.

## Run

From `C:\Users\KIIT\FactoryShield`:

```powershell
npm.cmd --prefix dashboard ci
npm.cmd --prefix dashboard run build
.\.venv\Scripts\python.exe -m factoryshield.dashboard_api
```

Open **http://127.0.0.1:8000/?workspace=simulation#monitor**. Existing virtual-environment dependencies
are sufficient; for a new environment install `requirements-dashboard.txt`
first. For frontend development use `npm.cmd --prefix dashboard run dev` with
the unchanged API running in another terminal. No new UI framework, routing
library, icon package, model or dataset is required. Inter is pinned and served
locally under its OFL-1.1 license, replacing the old IBM Plex font package.

## Operational workflows

- **Header:** select Warehouse simulation, an available local video or the
  optional webcam. Selection is a draft: a visible pending-source notice names
  the source of the current evidence. Press **Start new run** to apply it. The
  same primary control becomes **Pause playback** / **Resume playback** during
  a run. **Stop playback** retains a historical UNKNOWN snapshot; **Restart
  run** starts a new session and clears histories/events. There is no fake
  fast-forward, seek or frame-stepping control unsupported by the backend.
- **Monitor:** actual backend JPEG on the left (60%), calibrated plan on the
  right (40%). Video boxes, class/confidence labels, persistent IDs and pixel
  trails are the existing backend rendering. Simulation uses the existing
  schematic renderer and exact synthetic IDs, not fabricated YOLO detections.
  Additional measured contact trails are display projections through the
  backend-supplied homography, not a new calibration algorithm.
- **Telemetry:** processing capacity FPS, synchronous inference latency,
  current observed object count and risk come directly from backend fields.
  Simulation has absent inference latency, not zero. Backend paced FPS/RAM
  remain available in the context row while observations are current. FPS is
  not a camera-to-browser safety latency guarantee. Paused/stale/stopped or
  disconnected snapshots are labelled historical in both views; throughput,
  inference, active count and RAM are withheld rather than presented as live.
- **Inspection:** expand Object observations and pair analysis to inspect
  speed, position, separation, TCA, minimum separation, nominal/envelope TTC
  and all four forecast horizons. Unavailable values remain unavailable.
- **Overview:** source/session/calibration provenance, object/pair tables and
  complete existing validation limitations, including zero forklift recall
  in the previous diagnostic windows and synthetic risk-engine misses.
- **Events:** actual UTC-origin wall timestamps displayed in local time,
  capture seconds, pair IDs, readable recorded reasons, available geometry
  and risk. Filter by risk or search IDs/descriptions. Export JSON uses the
  original endpoint and includes the raw evidence. The compact monitor view
  shows the latest three transitions (two on short desktop viewports); it does
  not invent aisle-entry events. Mobile tables scroll locally with a readable
  description column and a pinned risk column.
- **Calibration:** inspect the supplied virtual camera identity, homography
  and fit diagnostics. Toggle the existing virtual calibration setting and
  restart explicitly. This cannot calibrate a video or claim physical accuracy.
- **Settings:** all original scenario, noise, camera angle, seed, detector,
  tracker, input-size and risk-bound controls remain. Changes apply with
  Apply and start new run. IDs/history/events reset only through that original
  backend session operation; no in-place evidence rewriting occurs.

Navigation uses accessible hash links; all five sections support direct URLs
such as `/#events` and `/#settings`. Native labelled inputs, visible keyboard
focus, polite risk announcements, scrollable evidence tables and responsive
navigation are retained. Multiple browser tabs still share one local session.
No camera opens until an explicit session start. Physical webcam testing was
**not performed**.

## Visual system

Centralized CSS variables define #F7F7F5 background, white surfaces, #18181B
text, #71717A secondary text and #E4E4E7 borders. Inter, small 4–6px radii,
8-point grouping, thin line icons and flat borders replace the previous dark
world. Color is used for class geometry and textual LOW/CAUTION/HIGH/UNKNOWN
states, not decorative gradients, glow or generic metric cards. See `DESIGN.md`
and `.impeccable/design.json` for the built design-system record.

The map now has floor x horizontal and y vertical, with a uniform metric scale.
Gray bays correspond only to the known synthetic renderer's bay footprints,
not measured racks in video. Circles represent configured risk footprints;
the rectangle/dot centres are identity glyphs, not measured body orientation.
Observed contacts remain solid; forecasts are dashed with markers for +0.5,
+1, +2 and +3 s. Forecast values are also tabulated. A conflict marker is the
model's predicted midpoint, not an actual impact.

Uncalibrated video displays an explicit unavailable map and UNKNOWN risk, even
when the camera shows valid tracks. Unknown data is never painted as safe.
Loading, errors, disconnection, occlusion, end-of-source and empty observations
have explicit states. The safety disclaimer is preserved on every section.

## Implementation boundaries

| File | Purpose |
|---|---|
| `dashboard/src/App.jsx` | Header, real sidebar navigation, section composition and persistent source/safety context. |
| `dashboard/src/useDashboard.js` | Reused polling/control behavior, generation guards, timeouts and fail-closed presentation, separate from layout. |
| `dashboard/src/components/Monitor.jsx` | Actual camera view, data-driven floor map and compact telemetry. |
| `dashboard/src/components/Evidence.jsx` | Existing observation/pair evidence, real event ledger, overview and calibration inspection. |
| `dashboard/src/components/Settings.jsx` | All original session settings, submitted to the unchanged API. |
| `dashboard/src/components/Shared.jsx` | Consistent small icons, risk text, panel headings and native numeric inputs. |
| `dashboard/src/presentation.js` | Pure formatting/derived display helpers; no risk classification or motion-estimation mathematics. |
| `dashboard/src/style.css` | Central design tokens, responsive layout and component states. |

## Verify

```powershell
npm.cmd --prefix dashboard test
npm.cmd --prefix dashboard run build
# Actual API must be running; uses installed Microsoft Edge headlessly:
npm.cmd --prefix dashboard run test:browser
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m pip check
```

Browser evidence lives under `outputs/frontend-redesign/browser/`: viewport and
full-page captures at **1920×1080**, **1366×768**, and **390×844**; video,
simulation, missing calibration and disconnected states; exported events and
machine-readable `report.json`. Checks measure the real 60/40 geometry, requested
palette, Inter, diagram text size, no horizontal page overflow and all original
workflows. Actual video checks use the installed custom weights, ByteTrack and
BoT-SORT, confidence and 640/960px settings. Source-error and zero-observation
checks are **explicit injected fixtures**, not claims of hardware failure or
real detector evaluation. No photograph from the reference is shipped.

Backend test output and preservation hashes are retained under `outputs/`.
Final verification: **239 backend tests**, **6 frontend tests** and **12 browser
workflow checks** pass; the production build and dependency check pass. All
35 backend implementation modules match their pre-redesign SHA-256 hashes.
The browser checks also assert two complete event rows at 1366×768 and three
at 1920×1080, current-video telemetry, historical/disconnected withholding,
and readable mobile table columns. The scoped finish review cleared all six
reported issues; see `reviews/frontend-redesign-review.md`.

This frontend verification does not establish real-world tracking or safety
performance, improve forklift recall, or replace independent evaluation.

Design workflow attribution: [Unslop by Damir Sokolovsky](https://github.com/heydamir/unslop),
CC BY 4.0. Installed project skills retain their original attribution.
