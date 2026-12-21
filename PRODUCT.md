# ForkSight AI

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

Researchers inspecting this local industrial-safety prototype, not operators relying on a certified warning system. No physical warehouse setup is available.

## Product Purpose

Upload recorded industrial CCTV, analyze it locally, investigate immutable tracked-frame evidence and export incident records. Keep synthetic calibration experiments separate. Make uncertainty and failure visible rather than implying safety.

## Capabilities and Constraints

- React and FastAPI dashboard over existing capture, detection, tracking, calibration, motion and risk modules; preserve their implementations.
- Video detections and synthetic observations must have explicit, separate provenance.
- User-measured planar reference points can enable experimental metric estimates for future analysis sessions. Their provenance remains unverified; absent calibration, timing or motion evidence means UNKNOWN.
- No training, dataset downloads, automatic uploads, braking or vehicle control.
- Local, single-worker research use with persistent, isolated analysis archives; no authentication or public deployment promised.
- Synthetic validation does not establish real-world tracking, motion or safety performance.

## Brand Commitments

Use the exact name ForkSight AI and the supplied original logo kit. The reference-led composition uses centered top navigation, a 68/32 dominant CCTV/inspector workspace and stable recorded evidence. Official orange #FF491D, ink #101114, paper #F5F5F2 and white #FFFFFF define both light and dark themes. Themes follow OS preference on first visit, persist explicit choices and never interrupt processing. Orange denotes brand/actions, not collision risk. Keep restrained green/amber/red/neutral risk semantics, explicit UNKNOWN states and a separate simulation lab. Internal factoryshield package, API routes, model filenames and workspace paths remain unchanged.

## Evidence on Hand

Existing Phase 1–6 modules, tests, local model weights, publisher-generated footage and user-supplied real/synthetic CCTV archives. The real archive has no object boxes, tracking IDs or measured collision labels, so quantitative real-world accuracy remains unavailable. See `docs/phase3_1-diagnostics.md`, `docs/cctv-investigation.md` and the supplied-footage report for scope and failures.

## Product Principles

- UNKNOWN is never safe or a numeric zero.
- An observed point is not a prediction; a simulated observation is not a neural detection.
- Show measured performance with its scope, not invented industrial accuracy.
- Preserve reproducibility and existing modules.
