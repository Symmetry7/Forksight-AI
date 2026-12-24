# Frozen V1 audit

Measured locally on 22 December 2026. This work retains the original checkpoint,
datasets, earlier outputs and public API. New evidence is private under `outputs/v2/`.
It does not establish improved detection accuracy or a completed V2 model.

## Reproduction

V1 SHA-256: `e7b3e62262a9805018fa3dc385b5a6e937ed81be60cba86c554fb71fcf3bad78`.
Loaded names are exactly `0: person`, `1: forklift`. CPU FP32, four Torch/OpenCV
threads, image size 640, confidence floor .10, NMS IoU .70, max detections 300.
No models or datasets were silently substituted.

| Real development clip | Prior forklift detection frames at .25 | Reproduced | Confirmed forklift track frames |
|---|---:|---:|---:|
| 0_te10 | 7 / 173 | 7 / 173 | 0 / 173 |
| 0_te11 | 16 / 173 | 16 / 173 | 15 / 173 |

Both complete prediction streams and presentation timestamps match the old caches
exactly in the corrected comparison. The first audit's comparison flag was false
because it compared in-memory tuple boxes to JSON list boxes; serialized records
were identical. That original report remains untouched. The `v1-after` run fixes
the comparison and records true for both sequences. This is a diagnostic-report
bug, not model nondeterminism.

All 346 frames were processed. These are detection-availability counts, **not
real recall**. The footage has no verified exhaustive boxes or ground-truth IDs.
The middle frame of 0_te10 was visually inspected: the prominent foreground
forklift has no box at .25 while a worker in the upper-right walkway is detected.
The image is `outputs/v2/benchmarks/v1-before/0_te10-0087.jpg`; matching JSON
retains every .10-floor candidate, confidence, tracker ID and lost-track state.
No manual box from this spot check is promoted to verified training ground truth.

## Failure separation and implementation review

| Question | Finding / remaining uncertainty |
|---|---|
| Class imbalance | Original source totals 2,443 person / 348 forklift. Preserved prepared corpus: 996 images, 2,428 person / 337 forklift; 799 train / 197 validation. Differences reflect earlier exclusions, not new deletions. |
| Domain shift | Training image-level provenance and capture groups unresolved. Real elevated industrial CCTV differs from source imagery; causal contribution cannot be isolated from this audit alone. |
| Mapping | Name-based adapter mapping is correct. Cars/trucks are excluded, never renamed. |
| Resize / letterbox | BGR uint8 originals go directly to Ultralytics; its stride-aware letterbox and original-coordinate result scaling are reused. Training square inputs versus rectangular inference are intentional library behavior, not manual stretching. Roboflow's proposed export is separately stretched to 640² and requires review. |
| Coordinate transforms | `boxes.data` already uses original pixels; no second unletterboxing occurs. Preview images resize only after inference and retain original-coordinate metadata. Existing boundary clipping truncates subpixel precision; a one-pixel boundary effect is not evidence that it causes the large real misses. |
| Filtering / NMS | .10 is a post-NMS cache floor. No claim is possible about suppressed or lower-score proposals from these caches. .25 reporting is independent of .10 tracker input. |
| Tracker thresholds | Dashboard low/high/new = .10/.25/.30; earlier CLI benchmark = .10/.50/.60. They must not be compared as identical runs. Both recorded in manifests. A new warning exposes a detector floor above the tracker low band without rejecting previously valid API inputs. |
| Initiation / expiry | Late tracks need confirmation; weak candidates may never start a track. Existing retention is 30 processed frames, not seconds. Kalman association uses fixed frame steps; irregular timestamps remain a tracking limitation. |
| Small objects | Prior NVIDIA window had many subpixel projected targets; 960 increased false forklift boxes without recovering valid matches. The obvious nearby 0_te10 miss shows tiny size is not the sole failure mode. |
| Occlusion / viewpoint | Lost identities are not observed boxes; history records matched detections only. Exhaustive occlusion/viewpoint labels are still missing. |
| Timestamp / frame dropping | Archival jobs consume every decoded frame and the upload's presentation timestamp array. Unreliable timing withholds metric motion. No frames were dropped to improve the reported throughput. |
| Model loading | Exact frozen weights and class names verified; no default COCO fallback. New registry binds future sessions to checkpoint hash, version and backend. |
| Archival performance | Full directory scans and repeated SQLite transactions cost more than geometry/JSON. See [performance measurements](performance-results.md). |
| Worker role | The detector cannot distinguish seated operators from walking workers. New annotation metadata retains roles. Production role inference remains unavailable; ambiguous worker/vehicle overlap is not proof of an independent pedestrian threat. |
| Mathematics | Existing TCA computes relative dot products with near-zero-speed handling and clamped horizon; circular TTC solves footprint contact separately. Synthetic regression tests cover these contracts. Real footprint dimensions, lens distortion and calibration uncertainty are not verified. |

Oracle-box versus V1-box tracking on eight synthetic scenarios isolates much of
the identity loss to detection/localization: see [tracking results](tracking-results.md).
It does not prove that association is perfect in real warehouses.

## Reproduce

```powershell
.\.venv\Scripts\python.exe scripts/audit_v2_baseline.py --output outputs/v2/benchmarks/repeat-01 --profile
.\.venv\Scripts\python.exe scripts/prepare_v2_review.py --output outputs/v2/failure_analysis/review-02
.\.venv\Scripts\python.exe scripts/evaluate_v2_cached.py --output outputs/v2/tracking/repeat-01
```

Use fresh output directories. The audit profile creates an isolated archive;
it never modifies the interactive application's stored sessions. Detector-only,
tracker-only and full-archive timings have separate scopes. Next: exhaustive
development annotations and a genuinely unseen, independently grouped real test
source; lowering a threshold alone cannot establish improved forklift recall.
