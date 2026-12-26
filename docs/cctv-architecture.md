# CCTV investigation architecture

## Implemented industrial extension — 26 December 2026

The original package/API structure below is retained. `industrial.py` supplies explicit class aliases, class-specific ID prefixes, visible/cumulative counts and conservative camera-cut detection. `industrial_risk.py` reuses `CollisionRiskEngine` for configured ground assets and adds exact swept-disc contact with convex measured exclusion polygons. It does not estimate mass or overhead height. Registry class declarations must match actual loaded checkpoint names; broader plumbing does not expand V1's two trained classes.

`AnalysisOptions` accepts a 1.5–5 s horizon, bounded ground-asset radii and up to 16 unique measured zones. Zones require finite convex geometry and calibration support; unconfirmed planes remain UNKNOWN. `FrameAnalyzer` stores per-worker interactions, metric motion state and session-local counts in every frame. Lost tracks are excluded from visible counts; cumulative confirmed IDs are not unique people. Suspected scene cuts reset tracker/motion, use scene-prefixed IDs and invalidate calibration. Abrupt illumination can trigger conservative resets; subtle camera drift may be missed.

Progress writes are limited to roughly four per second plus boundary/final updates; every frame is still inferred and archived. The single-worker loopback deployment remains a research workstation, not a multi-process production queue. React displays matching counts, per-worker risks and conditional measured floor points; zone changes affect new sessions only. Original replay, evidence, reports and both themes remain.

`process_industrial_demo.py` calls the same jobs/store in an isolated archive. `video_production.py` renders recorded results and a real Playwright dashboard recording to silent H.264. No detections or supported collisions are invented. Footage/output stays Git-ignored. [Matched performance measurements](v2/performance-results.md).

## Implementation plan

1. Stream browser-selected files to bounded, UUID-named local staging files.
   Validate extension, declared/actual bytes, every decoded frame, dimensions,
   finite FPS, duration and storage headroom. Commit only valid videos.
2. Use SQLite for videos, isolated sessions, timestamped frames and incidents.
   One background CPU worker owns a new detector/tracker per session. Both
   progressive preview and process-first use this same causal pipeline.
3. Save raw preview JPEGs and immutable frame evidence together. Replay,
   scrubbing, frame steps, incident screenshots and exports read those records;
   none rerun inference. Cancelled/interrupted runs retain an explicitly partial
   archive. Safe deletion is limited to this application's UUID directories.
4. Extend the existing calibration provenance contract explicitly for
   user-measured, unverified fixed-camera floor references. Reuse homography,
   motion and risk mathematics unchanged. Calibration is not safety validation.
   No calibration or insufficient motion/identity/contact evidence means UNKNOWN.
5. Make uploaded recorded footage the primary graphite workspace: approximately
   68% video, 32% object/pair/incident investigation. Keep the old simulation and
   camera workflows separate, with their original data provenance and tests.
6. Validate real upload and decoding, jobs, cleanup, cancellation, persistence,
   timestamp consistency, calibration gates and playback. Test controlled CV
   scenarios separately from actual local-model inference; never substitute a
   fixture's detector success for measured model recall.

## Reference review and reuse policy

Reviewed upstream commit `6fe85e69ee806c9dec742f8c2958eb3c0e97f1bb`
on 2026-12-21 through GitHub's API after the browsing tool could not retrieve it.
The API returned `license: null`, and the recursive tree contains no license
file. **No upstream source, interface, assets or models are copied or installed.**

[Exam Guard](https://github.com/Samira-Hassann/Exam-Guard-AI-Cheating-Detection-Tracking-Alert-System)
is a Tkinter desktop application, not a web-upload service. `app.py` uses a
native picker, a background thread, queued progressive frames and a separate
processed-playback workflow with seek/speed controls. `detector.py` confirms
events temporally and suppresses repeated alerts with a cooldown, then writes
screenshots. `database.py` persists timestamped identity, event and screenshot
references in SQLite; the history opens stored evidence. Those workflow ideas
inform ForkSight AI's independently written upload/job/archive boundaries.
Its cheating models, reported metrics and semantic decisions are not applicable
to industrial collision analysis. No Firebase or automatic model downloader is
introduced here.

## Scope change from the preceding digital-twin request

The latest brief makes CCTV ingestion primary. The bounded Blender preview and
original scripts from the preceding request are preserved, not represented as
a completed digital-twin deliverable. No long scenario render job was started.

## Implemented boundaries

- `cctv_store.py`: bounded full-decoding ingestion, presentation timestamps,
  safe UUID storage, SQLite sessions/frame JSON/incidents, owned-file cleanup.
- `cctv_analysis.py`: one cancellable CPU worker, a fresh detector/tracker and
  motion histories per session, exact-frame screenshots and transition dedup.
- `cctv_api.py`: browser streaming upload, reference calibration, job lifecycle,
  indexed replay, incident evidence and JSON/CSV exports. No arbitrary path API.
- `dashboard/src/cctv/`: independent source/job state, synchronized image+JSON
  player, investigator panels, reference editor and scoped design tokens.
- `main.jsx`: CCTV is default; query-selected legacy simulation remains intact.

The background worker uses existing VideoStream, detector and class-isolated
tracking adapters. User reference provenance extends FloorCalibration and
MotionObservation explicitly; homography fitting, velocity estimation and risk
mathematics are unchanged. A shared start gate prevents the legacy service and
uploaded analysis worker from concurrently resetting global tracker counters.
Only one API process is supported; this is not a distributed job system.

Images are written atomically before their frame records commit. Replay commits
an image and JSON together; frame epochs reject stale fetches on pause, source
switch and seek. Archived timestamps drive playback, with native frame stepping
retaining access to every analyzed frame. Missing images return controlled 404s
and the client withholds forecasts/assessment until matching evidence is restored.

User-entered floor points are frozen per analysis with measurement notes and
unverified provenance. Monotonic decoder timestamps are required for motion.
The bounding-box contact assumption must be acknowledged, but cannot be
independently validated by the application; occluded feet remain a limitation.
Scene coverage never becomes safe merely because no cross-class pair exists.

The default archive budget is one GiB, with two GiB free disk reserved. Large
uploads/archives fail explicitly, cancellation is cooperative and restarts mark
unfinished jobs interrupted. SQLite WAL files can disappear during scans; such
transient missing sidecars do not crash storage reporting. Explicit source
deletion touches only registered UUID paths and preserves research data.

No new UI/backend dependencies were needed. File bodies use streaming native
File bytes rather than requiring a multipart package. SQLite and a single
thread are deliberate local-tool choices, not a queue-service deployment claim.
