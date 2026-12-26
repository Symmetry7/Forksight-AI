# CCTV implementation validation

## Industrial delivery validation — 26 December 2026

New controlled regressions cover industrial taxonomy (without generic truck relabeling), both real tracker adapters on new categories, visible versus cumulative IDs, unknown movement, per-worker risk deduplication, camera cuts and calibration invalidation, exact original forklift-risk parity, measured-zone geometry/contact, overhead UNKNOWN, generalized dataset conversion and bounded source-matched resume. These fixtures validate software logic, not new detector accuracy.

Real execution used the frozen hash-registered checkpoint on two complete NVIDIA Warehouse_026 views: 3600/3600 frames retained, no frame skipping, all UNKNOWN without calibration. Both final H.264 videos passed complete FFmpeg decode; Video Understanding confirmed 1920×1080, 30 FPS, no audio, durations142.0/54.9667 s and visual source/overlay inspection. Actual Playwright recording of the working archive produced zero page errors. Final test counts and browser results are recorded in [progress](../progress.md); historical checks below remain dated snapshots.

Historical snapshot below. For the latest commands, verification date and
results, see [progress.md](../progress.md). The original twelve-check workflow
and the later thirteen-check branding review describe different dated scopes.

Current branding, theme and playback regression evidence is recorded in
[ForkSight AI verification](forksight-rebrand.md). This page preserves the
earlier implementation results rather than rewriting historical benchmarks.

Validated locally on 22 December 2026. This is implementation and research
evidence, not an industrial safety certification.

## Automated results

- **254 backend tests passed**, including actual encoded uploads, corrupt-media
  rejection, bounds, cancellation, restart/interruption, session isolation,
  storage races, missing JPEGs, calibration/timing gates and existing CV/math
  tests. Log: `outputs/cctv-validation/backend-tests.txt`.
- **11 frontend unit tests passed**; production Vite build succeeded. No new UI
  dependencies. `pip check`: no broken requirements.
- **12 CCTV browser checks passed** against the running FastAPI app and installed
  custom model, with no JavaScript page errors. Actual uploads, progressive and
  process-first modes, immutable replay, seeking/stepping/speed/fullscreen,
  incident evidence/filter/export, missing-image/network faults, cancellation,
  reference picking, keyboard-only calibration, pressed contrast, actual
  BoT-SORT/960 px execution, source/session reload and mobile navigation.
  Report: `outputs/cctv-validation/browser/report.json`.
- **12 legacy simulation/video browser checks passed**, no page errors, keeping
  old captures separate: `outputs/cctv-validation/legacy-browser/report.json`.
- **Three supplied-file browser runs passed**: real `0_te10`, real `0_te11` and
  synthetic text-free `clip_02`, with actual uploads, complete processing,
  same-frame seeking and unchanged stored identities after replay. All 430
  uploaded frames were UNKNOWN because no measured calibration was supplied.
  Report: `outputs/supplied-cctv-2026-12-22/browser/report.json`.
- Full model experiment: **40 supplied videos / 5,346 frames**; CRC/index hashes,
  decode counts, timestamps, raw predictions, fixed confidence comparisons and
  synthetic tracking metrics. [Results and limits](supplied-cctv-results.md).

Controlled crossing, stationary, occluded, multiple-object and empty-sequence
tests inject detector outputs into real encoded-video/ByteTrack integration.
They test pipeline behavior, **not YOLO accuracy**. Real recordings lack object
GT, measured floor references and independently verified collision boundaries.
Real tracking/collision accuracy remains unavailable. Physical webcams, GPU,
braking and vehicle control were not tested or added.

## Visual verification

Actual Edge screenshots were inspected at **1920×1080**, **1366×768** and a
**390×844** mobile viewport. The camera workspace measured approximately 68%
of the main two-column area at both desktop sizes, with no page overflow.
Frames, boxes, IDs and incident screenshots are actual pipeline output rather
than the reference image's warehouse photo. Evidence, calibration, disconnected,
loading and mobile states are captured separately. Direct source inspection
and a fresh independent UI review identified two issues, both corrected:

1. Keyboard users can now enter all four reference corners from blank fields;
   missing axes stay absent, and saving requires four complete finite points.
2. Scoped keyboard-pressed secondary buttons now have **8.45:1** contrast and
   visible focus; primary pressed controls retain their separate treatment.

The review's final disposition is **ship at the two-fix Verdict Pass scope**,
with no remaining scored concerns. It does not certify detector performance,
warehouse usability or physical safety. Actual captures live in
`outputs/cctv-validation/browser/` and
`outputs/supplied-cctv-2026-12-22/browser/`.

The design detector executed once and returned `[]`. Its first invocation's
unsupported target argument was rejected before execution. The optional
Impeccable first-viewport browser helper could not attach (OS error 10054);
successful direct Edge browser tests and screenshots provide the visual
evidence instead. The tool failure is retained in
`outputs/cctv-validation/first-viewport.txt`, not represented as a passed check.

## Preservation and reproducibility

Compared SHA-256 hashes against the earlier 35-module baseline. **32 match**.
Only `calibration.py`, `motion.py` and `dashboard_api.py` differ: explicit
user-measured provenance and new API composition/start gating. Existing
homography, motion and collision mathematics, detector, capture and tracking
algorithms were not rewritten. New CCTV modules compose them separately.
Report: `outputs/cctv-validation/core-preservation.json`.

Raw datasets, source ZIPs, model weights and previous benchmark results remain
unchanged. New archive runs and generated reports are private local outputs.
Unknown-license synthetic assets are not redistributed. No downloads, training,
cloud upload or physical camera test was performed for this work.

See [the demonstration guide](cctv-investigation.md) for execution commands,
storage cleanup, calibration assumptions and reproducible tests, and
[architecture](cctv-architecture.md) for reference-repository reuse decisions.
