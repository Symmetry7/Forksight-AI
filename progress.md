# ForkSight AI progress and evidence

Updated 26 December 2026. This is a project-level record from the first
implementation through the current research workflow and publication. Historical
test counts are dated snapshots, not a claim that every check was rerun today.
Detailed protocols and raw local outputs are linked below; ignored `data/`,
`models/` and `outputs/` are not part of the public repository.

## Current state

### Industrial implementation and real demonstration — 26 December 2026

This update supersedes older pending-acquisition and metadata-only statements while preserving their historical context. The existing package, previous checkpoints, datasets, mathematical algorithms and benchmark outputs are retained; no duplicate phase documentation or new notices file was created.

- **Research/reuse:** reviewed actual pinned source from nine industrial/tracking projects; [comparison and licensing decisions](docs/reference-review.md). Existing OpenCV and Ultralytics ByteTrack/BoT-SORT implementations are reused; no additional upstream code was copied or executed. Public GitHub API lists zero pull requests/reviews. The local hardening handoff and existing review findings were read; already-completed fixes were not reapplied.
- **Implementation:** eleven-class explicit taxonomy and checkpoint-name contracts; class-aware lazy tracking backends; visible versus cumulative confirmed-ID counts, hazardous/moving/unknown-motion assets, zone/risk worker counts; conservative camera-cut reset, identity segmentation and calibration invalidation. V1 remains a two-class detector, not an eleven-class trained model.
- **Risk:** original forklift mathematics retained with exact parity regression; configurable 1.5–5 s horizon, category-specific ground footprints, per-worker interactions, exact convex-zone swept-disc prediction and distinct nominal/uncertainty TTC. Unsupported overhead height, calibration, missing motion or footprints retain UNKNOWN. No physical mass or accident probabilities are inferred.
- **Dashboard:** matching-frame industrial counts, worker summaries, cumulative-ID disclosure, conditional measured floor map and measured-zone editor integrated into the existing inspector/settings. Pair horizon labels follow recorded settings. Original upload/session/replay/report workflows, light/dark themes and the separate simulation lab remain.
- **Data acquisition:** official LOCO ZIP769,055,500 bytes passed safe extraction/CRC. 5,593 authentic JPEGs; pinned COCO5,097 images/151,428 boxes, all names resolved uniquely, zero invalid box bounds. 496 archive images lack annotation records; person labels are absent. Everything remains quarantined for human completeness/capture review, not silently used as negatives. [Exact counts, hashes and commands](docs/v2/dataset-research.md).
- **Real footage:** downloaded and visually inspected publisher-identified real NVIDIA Warehouse_026 cameras0000/0001 and Warehouse_027 camera0000, each60 s/1800 frames/1080p. Only the authentic026 warehouse views are used in the final montage. They are synchronized views, clearly labeled edited multi-view footage, not one continuous120 s event. Source cards/licenses/hash manifests are retained locally; no generated industrial footage is used.
- **Actual processing:** both026 views processed completely:3600/3600 frames. Elapsed195.064 s/9.228 FPS and622.192 s/2.893 FPS under different workload/archive conditions, before progress throttling. All3600 assessments UNKNOWN without measured calibration. Cumulative tracks31person/2forklift and10person/4forklift are fragmented model IDs, not headcounts. Misses/false positives remain. Real detector/tracking/collision metrics are unavailable without GT.
- **Videos completed locally:** `outputs/demonstrations/final-2026-12-26/ForkSight-AI-technical-demo.mp4`142.0 s; `ForkSight-AI-social-demo.mp4`54.9667 s; `annotated-real-cctv.mp4`120.0 s. All1920×1080/30 FPS/H.264, no audio. Actual detector confidence/IDs/counts/trails, timeline and source credits are rendered from immutable analysis; real Playwright dashboard recording included. No supported collisions were available to dramatize. Full FFmpeg decode passed for both final edits; Video Understanding checked metadata and actual CCTV, dashboard and closing frames. Detected head regions blurred in exported CCTV; missed detections can leave regions unblurred. **Videos were not published.**
- **Optimization:** progress writes throttled without skipping/omitting frame evidence. Fresh alternating173-frame runs preserve all tracks exactly: baseline7.205/7.201 FPS, current7.211/7.284 FPS; progress writes175 versus82/81. About half the progress writes, but no meaningful total-FPS improvement established. [Matched measurement conditions](docs/v2/performance-results.md).
- **Training:** reviewed-class corpus preparation, trusted-local YOLO/RT-DETR families,640/960/1280 inputs, deterministic CUDA pilot/resume/checkpoint/validation workflow implemented. No CUDA device, authorized cloud GPU or complete expanded reviewed corpus was available: **no new training/checkpoint/accuracy improvement**. Existing V1 weights and experimental ONNX export remain the best available local artifacts.
- **Documentation/publication:** one rewritten technical README with actual application screenshot, Mermaid architecture, preserved three supplied reference images, measured evidence, explicit limitations and source credits. Existing architecture/dataset/tracking/performance/validation documents updated in place. Large data/media/cache/credentials remain excluded from Git. Ponytail's seven upstream skills installed locally; full/review/audit/debt guidance applied without inventing a token-savings figure or dropping required validation.

Final local verification: **308 backend tests passed in 63.679 s**, **22 frontend tests passed**, production build, editable package build/install, dependency check and static-site build pass. Actual-model CCTV browser 13 checks, legacy browser 12 checks, theme/playback 6 groups (160 samples, zero inspector movement, no API mutations), publication 2 groups / 9 captures, and real-archive dashboard recording/settings validation pass with zero page errors. Browser reports are under ignored `outputs/demonstrations/verification-2026-12-26/`; capture/recording evidence is under `dashboard-capture-2026-12-26/`.

The final Ponytail-style correctness/load review assumes one loopback user and a bounded single worker. It caught and fixed stale hardcoded three-second UI labels, conflated nominal/uncertainty zone TTC, missing source-byte checks before production, and write-capable store initialization during read-only video export. Source-matched resume and generalized class conversion have regression coverage. No source code was copied merely to add another detector/tracker abstraction; no per-repository token-savings claim is made. Real accuracy, GPU execution, legal compatibility and independent privacy clearance were not verified. Final Git staging excludes all dataset/model/video outputs; synchronization/hosted CI must be checked against the resulting commit, not inferred from local tests.

Remaining external research gates: expert complete labels/capture-group adjudication, independent real GT and outcomes, authorized CUDA training and model comparison, independently measured camera/asset geometry, legal compatibility/privacy review, and a better large continuous multi-equipment CCTV source. These are not reported as completed experiments. Source synchronization does not publish local videos, datasets or models.

| Area | Status |
| --- | --- |
| Application | Local FastAPI + React CCTV investigation workflow and separate synthetic simulation lab are implemented. |
| Default model | Frozen custom two-class YOLO11n V1, selected only when the local checkpoint matches its registered SHA-256. Weights are not published. |
| V2 | Research pipeline, annotation gates and training/evaluation tooling exist. No reviewed V2 training corpus, trained V2 checkpoint or independent real evaluation exists. |
| Safety claim | None. Missing detection, calibration or trustworthy timing yields UNKNOWN; this is not a protective system. |
| License | Original project code and project-authored documentation: [research-only noncommercial terms](LICENSE.md). Third-party material remains under its own terms. |

## Milestones, from initial work to publication

| Stage | Work completed | Evidence |
| --- | --- | --- |
| Capture and detection | OpenCV frame ingestion, metadata and processing metrics; optional YOLO detection and bounded CPU benchmarks. | [Implementation history](docs/implementation-history.md), [benchmark guide](docs/benchmarking.md) |
| Dataset and V1 baseline | Audited Construction-PPE source, prepared a two-class person/forklift dataset, wrote a controlled Colab recipe, verified the returned checkpoint and integrated it locally. | [Dataset audit](docs/dataset-audit-2026-12-20.md), [Phase 2F](docs/phase2f-results.md) |
| Tracking | Added class-aware ByteTrack and BoT-SORT, track IDs and trails, synthetic identity evaluation and identical-input speed comparison. | [Phase 3](docs/phase3-tracking.md), [diagnostics](docs/phase3_1-diagnostics.md) |
| Calibration and motion | Added measured floor homography with provenance/geometry gates, timestamped velocity and a constant-velocity forecast. | [Phase 4](docs/phase4-calibration.md), [Phase 5](docs/phase5-motion.md) |
| Experimental risk | Added TCA, circular-footprint TTC, uncertainty handling and explicit UNKNOWN propagation with synthetic scenarios. | [Phase 6](docs/phase6-collision-risk.md) |
| Dashboard and CCTV archive | Built the React/FastAPI workstation: upload validation, progressive or process-first analysis, persistent sessions, exact-frame replay, calibration, incidents and evidence export. | [CCTV guide](docs/cctv-investigation.md), [implementation validation](docs/cctv-validation.md) |
| Separate simulation | Kept exact synthetic ground truth distinct from detector/tracker IDs and real-footage claims. Prepared the Blender/timeline build map. | [Phase 8 map](docs/phase8-project-map.md) |
| Identity and publication | Integrated the supplied ForkSight AI brand kit, dual themes, real application screenshots, GitHub Pages guide, CI and public documentation. Renamed links to `Symmetry7/Forksight-AI`. | [Rebrand verification](docs/forksight-rebrand.md), [publication record](docs/github-publication.md) |
| V2 research | Reproduced V1 misses, researched candidate datasets, defined taxonomy and provenance gates, prepared CVAT review tasks, group-safe dataset conversion, TrackEval bridge, CUDA training recipe, ONNX comparison and hash-pinned model registry. | [V2 status](docs/v2/final-comparison.md), [dataset research](docs/v2/dataset-research.md), [quality gates](docs/v2/dataset-quality.md) |
| Final review and handoff | Fixed upload double-accounting, selected-model V1 dependency, registry readiness for tampered weights and missing V2 report links; reorganized the README and pushed commit `62113a5`. Added the requested license and this record afterward. | [Commit 62113a5](https://github.com/Symmetry7/Forksight-AI/commit/62113a5) |

The initial public platform is commit `a5083b1`; `5b31201` corrected repository
rename/Pages links, `5e0865c` recorded publication verification, and `62113a5`
added V2 research and the refreshed README. The first commit is a repository
snapshot; the detailed phase documents above preserve the earlier sequence.

## Model and data evidence

- V1 uses exact classes `0: person` and `1: forklift`. The returned checkpoint
  hash is `e7b3e62262a9805018fa3dc385b5a6e937ed81be60cba86c554fb71fcf3bad78`.
  Its preserved training/validation split has 799/197 images. Training labels
  contain 1,958 person and 274 forklift boxes; validation has 470/63.
- Exported V1 validation summaries report person precision/recall
  94.16%/88.30%, mAP50 93.29%, and forklift precision/recall 79.65%/79.37%,
  mAP50 81.16%. These are validation-set results, not independent warehouse CCTV
  estimates. Forklift support is small and source/capture independence is
  unresolved. [Method and limitations](docs/phase2f-results.md).
- The supplied-footage evaluation decoded 40 videos and 5,346 frames. It found
  forklift detections in 7/173 frames of real `0_te10` and 16/173 of `0_te11` at
  confidence 0.25. The visible forklift in the main screenshot is missed. These
  are detection-availability observations, **not recall**. [Full study](docs/supplied-cctv-results.md).
- The V2 inventory verified 996 baseline image/label hashes and counted 2,428
  person / 337 forklift boxes. **Zero images have exhaustive human V2 review.**
  Sixteen development video tasks cover 2,658 frame-review entries, with 48
  spaced previews. Their auto-boxes are proposals, not ground truth.
- The proposed 392-image Warehouse Safety sample is not downloaded: anonymous
  export required credentials. LOCO, Traore and other sources were researched
  with license/provenance and duplicate-source caveats. The target 5,000–15,000
  images is a plan, not an achieved dataset. [Acquisition status](docs/v2/dataset-research.md).
- V2 conversion requires explicit person/forklift class mapping, complete human
  review, source/license provenance, scene groups and an unseen-source
  attestation for test data. Exact/near duplicates stay grouped. The training
  gate currently reports false. [Dataset contract](docs/v2/dataset-quality.md).

## Issues addressed

| Issue | Resolution or present state |
| --- | --- |
| Generic COCO detection has no forklift class | Use a verified two-class checkpoint; do not relabel cars/trucks. |
| Real footage can show a missed forklift | Retain UNKNOWN and publish the miss. Requires new data/labels and independent testing; still open. |
| Uncalibrated pixels or unreliable timing can look precise | Withhold metre-based motion and conflict estimates, record provenance and expose UNKNOWN. |
| UI could show stale or mismatched evidence | Rebrand/playback work synchronized frame and inspector updates, retained matching evidence while buffering, and reset it on source/session changes. |
| Settings route opened the old workspace; keyboard calibration had gaps | Explicit simulation-only route; complete finite keyboard floor-reference entry and focus/contrast fixes. |
| Detector floor above tracker low threshold silently discards association candidates | Added a settings/API configuration warning without changing valid historical thresholds. |
| Upload charged declared bytes and streamed chunks twice | Check current headroom, then account for each received chunk once; integration test added. |
| Selecting V2 still required the V1 file | Resolve the selected registry entry before loading its model; candidate-path regression test added. |
| Registry could display altered weights as available | Availability now verifies the actual checkpoint SHA-256. |
| V2 documentation linked to missing result pages | Added status, performance and tracking summaries, with their evidence limits. |
| Full CCTV suite timed out twice in one loaded combined run | The two tests passed individually and the 14-test CCTV suite plus 14-test V2 suite passed together on rerun. Treat the 15-second polling bound as a possible test-environment flake. |

## Performance, with distinct measurement scopes

| Run | Result | Scope and limit |
| --- | --- | --- |
| V1 Phase 2F CPU baseline, 132 frames | Median inference 81.22 ms, p95 89.12 ms; end-to-end 11.61 FPS. | Earlier fixed benchmark settings; not a sustained camera-rate guarantee. |
| Supplied clips, 22 December | Decode + detector about 16.71 FPS on real footage; 17.01–17.51 FPS on synthetic variants. | Excludes full archive, model load and most tracker/storage work. |
| Browser archival runs | Real `0_te10` 3.06 FPS, `0_te11` 2.67 FPS; synthetic clip 2.48 FPS. | Complete uploaded-video analysis, per-frame JSON/JPEG and replay archive. All uncalibrated frames stayed UNKNOWN. |
| Isolated V1 archive profile, historical | 173 frames in 21.81 s (7.94 FPS). `check_space` 189 calls / 4.04 s; `save_frame` 173 calls / 8.60 s. | Inclusive timings overlap and cannot be summed. See the dated post-change measurement below. |
| 26 December, post-credit isolated archive | 173 frames in 14.756 s (11.731 FPS); `check_space` 189 calls / 58.10 ms; `used_bytes` 3 calls / 17.88 ms; `save_frame` 3.272 s; `save_session` 1.418 s. | Cold startup + decode/inference/tracking/archive; excludes HTTP/frontend. All frames UNKNOWN. Single short development clip; not a controlled speedup attribution or safety validation. |
| Experimental V1 ONNX export, 58 sampled frames | PyTorch median/p95 52.65/60.33 ms; ONNX 40.41/45.62 ms. Script's prediction-parity tolerance passed. | Warm four-thread CPU adapter only; no independent accuracy result or default-backend switch. |

The performance rows come from different workloads and dates. They are not a
single speedup comparison. See [Phase 2F](docs/phase2f-results.md),
[supplied footage](docs/supplied-cctv-results.md) and
[V2 performance notes](docs/v2/performance-results.md).

## Validation record

| Date/scope | Recorded checks | What they establish |
| --- | --- | --- |
| 21 December, V1 integration | 115 backend unit tests; trusted checkpoint and 16 exported artifact checks. | Import/integration and consistency, not real-world accuracy. |
| 22 December, CCTV implementation | 254 backend tests, 11 frontend unit tests, 12 CCTV browser checks and 12 simulation browser checks. | Application behavior with local fixtures/model. |
| 22 December, publication | 259 backend tests, 16 frontend tests and production build; three static pages checked at desktop/tablet/mobile widths; GitHub source checks and Pages deployment completed. | Publication and UI behavior. [Record](docs/github-publication.md). |
| 24 December, V2 review | 14 V2 research tests, 14 CCTV tests, 16 dashboard tests, production dashboard build, Python compilation, JSON parsing, Git whitespace check and 26 README links. | Focused regression/data-gate validation; the combined backend rerun passed 28/28. |
| 26 December, hardening | 286 backend tests, 21 frontend unit tests, production build; 13 CCTV and 12 legacy browser checks, 6 theme/playback groups, 2 publication groups across 9 page/viewport captures, and 2 extra input/idle-polling checks passed. | Source hardening and application behavior; all browser reports recorded zero page errors. [Commands, changes and remaining work](docs/hardening-2026-12-26.md). |
| 26 December, README gallery follow-up | Three supplied warehouse references added with original bytes, captions and separate image credits; 6 publication checks passed. | Gallery illustrations are explicitly separated from application/model evidence. All source changes committed at the user's request; hosted CI awaits push. |

`tests/test_v2_research.py` covers mapping, invalid boxes, COCO/VOC/YOLO
conversion, grouping/split locks, review gates, file integrity, model hashes,
storage reservations, training bounds and CVAT interpolation. The new CCTV
checks cover stream accounting and selected-model independence. [V2 testing
context](docs/v2/dataset-quality.md).

## Remaining gaps and next decisions

1. **Independent real ground truth:** Annotate complete person/forklift boxes,
   IDs, worker roles, occlusion and relevant camera/floor measurements on new
   footage. Existing `0_te10`/`0_te11` are development clips, not held-out tests.
2. **Acquisition and provenance:** Obtain permitted bounded datasets, verify
   image-level rights and source groups, resolve missing-person labels, and
   exclude mirrored/augmented duplicates from independent splits.
3. **V2 training and comparison:** Train only after the review gate passes;
   compare V1/V2 on a frozen independent real test set and record per-class,
   small-object, occlusion and tracking metrics before any promotion.
4. **Tracking and risk validity:** Real HOTA/IDF1/MOTA, missed-conflict rate,
   warning lead time, calibration error and operator-versus-pedestrian handling
   remain unknown. Synthetic tests cannot substitute for these measures.
5. **Throughput:** Remeasure the full archival job after the storage change;
   test sustained workloads before making any camera-rate claim. ONNX parity on
   58 frames alone is insufficient for deployment.
6. **Operational boundary:** No physical camera, GPU deployment, braking,
   safety interlock, or industrial safety certification was performed.

## Reproduce and navigate

The [README](README.md) contains the current local setup. For software tests:

```powershell
$env:PYTHONPATH='src'
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
npm.cmd --prefix dashboard test
npm.cmd --prefix dashboard run build
```

For V2 commands, start with [the research status](docs/v2/final-comparison.md).
Use fresh output directories. Generated benchmark reports and footage stay
local under ignored `outputs/`; no private clips, checkpoints or API credentials
are committed.
