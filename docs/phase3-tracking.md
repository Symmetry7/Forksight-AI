# Phase 3: class-aware multi-object tracking

Implemented and measured **21 December 2026**. Tracking uses existing detection
outputs and capture; no homography, physical speed, trajectory forecasting,
collision risk, dashboard or training is introduced. **Real-world tracking
metrics remain unavailable.** See [dataset provenance/downloads](tracking-datasets.md).

## Architecture and decisions

`VideoStream → Detector.detect → Tracker.update → drawing/logging`

- **Preserved boundaries:** `video_stream.py` and `detection.py` are unchanged.
  Tracking is optional. Both adapters accept the same immutable `Detection`
  records; they do not call `YOLO.track()` or rerun detection. Detection-only
  CLI behavior remains available and keeps its confidence-0.5 default.
- **Actual adapters:** `ByteTrackAdapter` and `BoTSORTAdapter` wrap the pinned
  installed Ultralytics implementations. `Tracker` is the interchangeable
  protocol. A small NumPy results adapter supplies boxes/confidence to the
  backend; no tracker algorithm was copied from an external repository.
- **Class-aware identities:** separate association instances for pedestrian and
  forklift prevent cross-class matching. Public integer IDs are unique across
  both classes within one session, independently of class-local backend IDs.
  `person` is displayed as `pedestrian`; other vehicles are never forklifts.
  A detector class flip can still create a new identity in the other class;
  this is not semantic correction or cross-class ReID.
- **BoT-SORT scope:** ReID is off and `gmc_method="none"`. No appearance weights,
  transforms or homographies are loaded/estimated. This fixed-camera baseline
  compares ByteTrack's XYAH and BoT-SORT's XYWH association filters, **not the
  full appearance/GMC-enabled BoT-SORT configuration**. Published scores for
  different configurations cannot be substituted for our measurements.
- **Occlusion:** lost tracks are retained for 30 processed frames. High/low-score
  association can recover IDs during short misses; longer gaps expire IDs.
  New post-first-frame tracks need confirmation. Reappearance after expiry
  gets a new ID; identity across long occlusion is not guaranteed.
- **Observed positions only:** output boxes are the current matched detector
  boxes, not extrapolated Kalman boxes. History stores box-center pixels, frame
  number and timestamp. Missed frames produce no invented positions or boxes.
  Trails break across missing frames; they are historical, never forecasts.
  Backends use their normal internal current-frame Kalman association step;
  no future trajectory is exposed or estimated as a separate application feature.
- **Bounded state:** each retained ID stores at most 90 measured positions;
  histories/public mappings are removed after expiry. `reset()` starts a new
  session, clears all state and restarts IDs. Numbers do not identify people
  across cameras, files, restarts or sessions. Optional JSONL logs preserve the
  full observation stream on disk without retaining it all in RAM.
- **Timebase:** file timestamps are `(frame_number - 1) / source_fps`, or an
  explicit `--tracking-fps` override. Missing file FPS is an error, not a silent
  wall-clock replacement. Webcam timestamps use monotonic frame-arrival time,
  not device exposure timestamps. Variable-frame-rate files require a future
  decoder/PTS-aware timebase; this phase assumes constant-FPS file metadata.
  Buffer length is frames, not guaranteed elapsed seconds, especially on cameras.
  Timestamps are observation/log metadata: the backend takes one fixed Kalman
  step per processed frame, not a variable-delta-time filtering step. Irregular
  sampling or long wall-clock gaps can therefore degrade association.
- **Thresholds:** detector floor 0.1 in tracking mode; high association 0.5,
  low association 0.1, new-track confidence 0.6, match cost threshold 0.8,
  score fusion on. These conservative shared prototype settings are **not
  calibrated safety thresholds**. Passing `--confidence 0.5` removes low-score
  rescue candidates and prints a warning. Python `TrackerConfig` exposes the
  shared association settings; history/buffer are also CLI-configurable.
- **Offline runtime:** tracking/benchmarks disable telemetry/cloud integrations,
  reject inherited cloud credentials and use workspace settings. `lap==0.5.12`
  was explicitly installed (1.5 MB Windows wheel) and pinned. Missing dependencies
  fail before the backend can auto-install them. No new detector/ReID download
  or automatic upload occurs.

The existing [Ultralytics tracking documentation](https://docs.ultralytics.com/modes/track)
and installed 8.4.250 source were inspected. Existing Ultralytics dependency
terms remain **AGPL-3.0**; original upstream ByteTrack/BoT-SORT repositories
publish MIT licenses, but that does not relicense the installed implementation.
Sources: [Ultralytics license](https://github.com/ultralytics/ultralytics/blob/main/LICENSE),
[ByteTrack license](https://github.com/FoundationVision/ByteTrack/blob/main/LICENSE),
[BoT-SORT license](https://github.com/NirAharon/BoT-SORT/blob/main/LICENSE).
No external tracker source was vendored or modified.

## Evaluation definitions

Sequence JSON explicitly declares `synthetic`, `annotated` or `detections_only`,
consecutive frame numbers, increasing timestamps and per-frame detections.
Annotated data must supply `ground_truth` even for empty frames. Positive
identity numbers must be unique within each frame and cannot change class.
An image/slideshow or an unannotated detection stream cannot produce ID scores.

- **Matching:** class-aware box IoU ≥ 0.5, optimal one-to-one assignment, with
  priority for valid matches continuing the immediately previous frame.
- **ID switches:** an annotated object's matched predicted ID changes relative
  to its last matched ID, including recovery after a missed interval.
- **Fragmentation:** a visible GT object transitions matched → unmatched →
  matched. An object absent from visible GT is not treated as a missed visible
  object. Maintaining an ID through a detector gap can avoid a switch but still
  incur fragmentation because no unobserved output boxes are fabricated.
- **IDF1:** accumulate all class-compatible IoU-qualified identity-pair matches
  over the sequence, then optimally assign complete identities globally.
  `IDF1 = 2 IDTP / (2 IDTP + IDFP + IDFN)`. This is not frame recall or an average
  of per-frame F1. Classes/sequences aggregate integer counts, not percentages.
  Empty GT plus empty predictions gives undefined/null IDF1, not a perfect score.
- **Evaluator scope:** original project implementation, checked with
  hand-computed examples and brute-force small assignments. Metric concepts
  were checked against the primary [TrackEval identity](https://github.com/JonathonLuiten/TrackEval/blob/master/trackeval/metrics/identity.py)
  and [CLEAR](https://github.com/JonathonLuiten/TrackEval/blob/master/trackeval/metrics/clear.py)
  implementations ([MIT](https://github.com/JonathonLuiten/TrackEval/blob/master/LICENSE));
  their source was not copied. We do not claim numerical certification against
  the official evaluator or MOTChallenge leaderboard compliance. Dataset-specific
  distractor/ignored-region/visibility preprocessing is not implemented here.

## A. Generated exact-GT scenarios: association diagnostics

Six deterministic scenarios, seed 42, 10 FPS, **500 total frames** and **2,594 GT
boxes**. Known detections are derived with explicit jitter, low scores, misses
and occasional false positives; there is **no neural-network inference**.
Crossing continues after intersection, and stationary/late-entry/empty scenes
are included. GT remains independent of the injected detector errors.

Both trackers give identical accuracy in all three fresh-process repeats:

| Scenario | Frames | IDF1 | ID switches | Fragmentations |
| --- | ---: | ---: | ---: | ---: |
| Multiple objects, cross-class overlap/crossing | 80 | 100.00% | 0 | 0 |
| Same-class crossing | 80 | 100.00% | 0 | 0 |
| Partial occlusion, missed/low-score detections, false boxes | 80 | 98.11% | 0 | 1 |
| Empty/late birth, stationary objects and short reappearance | 80 | 95.89% | 0 | 1 |
| Long occlusion beyond buffer, reappearance | 80 | 82.27% | 1 | 1 |
| Crowded 16-object scene, changing box size and random misses | 100 | 96.17% | 0 | 88 |
| **Micro aggregate** | **500** | **95.74%** | **1** | **91** |

Per-class aggregate: pedestrian **94.76% IDF1**, 1 switch / 51 fragments;
forklift **97.05% IDF1**, 0 switches / 40 fragments. The long-occlusion switch is
expected after retirement, not evidence of long-gap ReID. Many fragments reflect
the deliberately injected detection gaps. Perfect crossing on these simple
constant-motion fixtures does **not** establish robust real crossings.

Tracking-only update latency, one CPU thread, pooled across 1,500 measured
frame updates per tracker (3 × 500):

| Tracker | Mean ms | Median ms | p95 ms |
| --- | ---: | ---: | ---: |
| ByteTrack | 1.436 | 1.012 | 3.891 |
| BoT-SORT, no ReID/GMC | 1.231 | 0.833 | 3.316 |

Five warm-up frames use a discarded tracker; measured state starts at frame 1.
Timing includes adapter validation/association/ID/history updates, but excludes
construction, cache decoding, drawing, GT scoring and detection. Order alternates
between repeats. Final measurements ran without concurrent unit tests or data
downloads. `outputs/phase3/tracking/` is an earlier exploratory run, **not** the
reported final run. Final fixtures, predictions and raw timings are under
`outputs/phase3/synthetic_final/`.

![Observed trails after short occlusion](../outputs/phase3/synthetic_final/bytetrack_trails.png)

## B. Downloaded synthetic warehouse: fixed YOLO inputs

This is **publisher-declared synthetic**, not real CCTV. Use the licensed,
hash-verified NVIDIA camera 0000 prefix described in the dataset document:
300 frames, 1920×1080 / 30 FPS, 7 person and 2 forklift identities.
Genuine custom YOLO11n detections are cached **once** at confidence 0.1 / 640px /
FP32 / CPU. Both trackers then consume the exact same JSON without running YOLO.

| Metric | ByteTrack | BoT-SORT, no ReID/GMC |
| --- | ---: | ---: |
| Person IDF1 | 50.49% | 50.49% |
| Forklift IDF1 | **0.00%** | **0.00%** |
| Micro IDF1 | **35.54%** | **35.54%** |
| ID switches / fragments | 0 / 7 | 0 / 7 |
| Matched GT boxes / missed GT boxes | 360 / 1,305 | 360 / 1,305 |
| False-positive tracked boxes | 1 | 1 |
| Tracking-only mean / median / p95 ms | 0.675 / 0.587 / 1.148 | 0.745 / 0.607 / 1.436 |

These identity scores depend on the **fixed detector's errors**, not just the
association algorithm. Raw detections contain 616 pedestrian and 356 forklift
boxes, but **no forklift candidate reaches 0.5** and therefore none reaches the
0.6 new-track threshold. Both trackers produce **zero confirmed forklift
tracks**, miss all 600 forklift GT boxes and miss 705 person GT boxes. The
first-frame forklifts are tiny (one is only 1×8 pixels at source resolution).
Zero switches here is emphatically **not good system accuracy**. Lowering
thresholds post hoc would require a new labeled calibration experiment and may
admit false positives; it is not silently done to improve this report.

Only visible GT boxes are scored. The converted annotation rules and four
excluded degenerate boxes are logged in the cache, without changing originals.
This short, selected view cannot establish generalization or independent
training-scene separation. Predictions, per-class counts and each repeat's
latencies are in `outputs/phase3/public_replay/`.

![Publisher GT left; actual custom detections right](../outputs/phase3/public_sample/gt_vs_detection_1.jpg)

## C. End-to-end CPU detection + tracking + rendering

Hardware: **Ryzen 7 8840HS**, Windows 11, 8 cores / 16 logical CPUs, 31.28 GiB
OS-visible RAM; PyTorch 2.16.0 CPU-only, Ultralytics 8.4.250, LAP 0.5.12,
NumPy 2.5.5, OpenCV 5.1.0.95. Same trained checkpoint and same original camera
0000 MP4, first 300 frames, confidence 0.1, nominal input 640px, FP32 batch 1,
four effective PyTorch/OpenCV threads, five excluded warm-up calls. Identities
are reset after warm-up. Three isolated process repeats per tracker, alternating
order; 900 measured frames each.

| Tracker | Mean inference ms | Mean tracking ms | CPU pipeline FPS | Repeat FPS range | Peak sampled RSS MiB |
| --- | ---: | ---: | ---: | --- | ---: |
| ByteTrack | 55.20 | 1.046 | **15.23** | 14.78–15.49 | 442.56 |
| BoT-SORT, no ReID/GMC | 55.10 | 1.051 | **15.27** | 15.11–15.40 | 444.30 |

End-to-end includes **decode + custom detection + association/history + trail/
box rendering + overlay + sampled memory + detection-input hashing**. It
excludes model construction, warm-up, GUI wait, disk video export and the final
EOF read. Inference includes preprocessing, forward, NMS and box transfer; it
is not pure forward latency. RSS is sampled process memory, not an OS peak.
Source frames remain 1920×1080; default detector rectangular letterboxing at
nominal 640 differs from Phase 2F's square slideshow workload. Do **not** call
the FPS difference from Phase 2F a model improvement.

All six runs have the **same detection-input digest**, also equal to the cached
inputs used in B:
`04a29d01115c567a284986d10947d04fb6655a58b6c943b144f3f90870d4876d`.
Thus speed/identity comparisons do not hide rerun detection differences.
No GT scoring runs inside the pipeline timing. Tracker-only latencies in A/B
and full-pipeline FPS in C have different boundaries and thread/load conditions;
their reciprocals are not interchangeable.

The system does **not** process every frame of this 30 FPS input in real time.
No frame dropping is introduced to inflate throughput. Camera buffering, GUI
overhead, sustained thermal behavior, other views and crowded scenes need more
measurement. Raw samples/hashes/environment:
`outputs/phase3/end_to_end_cpu.json`; combined measured summary:
`outputs/phase3/summary.json`.

## Default recommendation

Keep **ByteTrack** as the **provisional engineering default**, not a proven
general-purpose winner. Both adapters tie on all measured identity metrics.
ByteTrack has slightly lower update cost on the actual warehouse detections
(0.675 versus 0.745 ms); full CPU pipeline FPS is effectively tied within repeat
variation. It also avoids unused BoT-SORT features in this intentionally
appearance/GMC-free fixed-camera configuration. **BoT-SORT is faster on the
generated crowded-mixture replay**, so ByteTrack is not universally faster.
More cameras, object densities and appearance-enabled experiments could reverse
the choice. Neither tracker solves the demonstrated detector recall bottleneck.

## Commands

From `C:\Users\KIIT\FactoryShield`; the existing custom model is retained.
No detection weights or training datasets download during tracking.

```powershell
# Interactive tracking; swap bytetrack for botsort without changing the detector.
.\.venv\Scripts\python.exe -m factoryshield --video "C:\videos\warehouse.mp4" --track --tracker bytetrack --model models/factoryshield_phase2e_best.pt --device cpu --confidence 0.1 --track-buffer 30 --trail-length 90 --track-log outputs/tracks.jsonl

# Generated short local video; headless EOF/ID-log smoke, not neural accuracy.
.\.venv\Scripts\python.exe -m factoryshield --video outputs/phase3/synthetic_final/bytetrack_occlusion.avi --track --tracker botsort --model models/factoryshield_phase2e_best.pt --no-display --track-log outputs/phase3/repeat_tracks.jsonl

# Reproduce exact-GT fixtures and tracking-only benchmark; use NEW output paths.
.\.venv\Scripts\python.exe scripts/benchmark_trackers.py --output outputs/phase3/synthetic_repeat --repeats 3

# Replay the exact cached warehouse detections; no model loading/inference.
.\.venv\Scripts\python.exe scripts/benchmark_trackers.py --sequences outputs/phase3/public_sample/sequence.json --output outputs/phase3/public_repeat --repeats 3

# Re-cache genuine detections from the licensed synthetic camera prefix.
.\.venv\Scripts\python.exe scripts/prepare_public_tracking_sample.py --output outputs/phase3/cache_repeat --max-frames 300

# Actual full CPU pipeline benchmark on the same video and detection settings.
.\.venv\Scripts\python.exe scripts/benchmark_models.py --models models/factoryshield_phase2e_best.pt --devices cpu --video data/public_tracking/nvidia_warehouse020/Camera_0000.mp4 --trackers bytetrack botsort --confidence 0.1 --image-size 640 --threads 4 --warmup 5 --max-frames 300 --repeats 3 --output outputs/phase3/pipeline_repeat.json

.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Log parents are created; JSONL logs and tracking-replay directories are new-only.
The older model/pipeline benchmark writes its explicit `--output` report, so
choose a fresh filename to preserve earlier runs.
Detection-only `--detect` and plain Phase 1 playback remain supported. UI display
requires a real desktop session; automated rendering/headless tests do not prove
physical camera or interactive GUI functionality.

## Tests and remaining limitations

Tracking tests run installed ByteTrack/BoT-SORT on generated detections, **without
neural-network weights, external datasets, model downloads or training**. Tests
cover persistent cross-class-isolated IDs, reordered rows, misses, weak-score
rescue, confirmation, stationary targets, expiry/reappearance, bounded histories,
interleaved adapter isolation, reset, invalid input, actual no-ReID/no-GMC settings,
gap-breaking trails, capture/EOF/JSONL wiring, metric arithmetic/optimal assignment,
GT conversion and acquisition bounds. Existing capture/detection tests remain.

These checks cannot certify safe industrial deployment. In particular:

- Synthetic geometry is deliberately simpler than CCTV; public simulator labels
  are not an expert audit. No real annotated tracking sequence was evaluated.
- MOT17's downloaded packet is future-use material only, with separate terms
  and benchmark preprocessing needs. No real-world person/forklift IDF1, switches,
  fragmentation or accuracy is claimed or filled in from synthetic numbers.
- Identity retention can fail at close same-class crossings, major class errors,
  long gaps, duplicate detections, abrupt camera/object motion or box scale shifts.
- Histories are box centers in pixels, not ground contact points or physical
  distances. No speed, motion intent, depth or collision inference follows from
  a track. The demonstrated public-view forklift failure remains unresolved.
- Thresholds, lost duration and trail length need deployment-specific validation;
  no thresholds or weights were tuned/trained on the reported evaluation window.

Verification: **144 tests passed**, `pip check` found no broken requirements and
source/scripts/tests compiled. Real custom-model headless CLI playback also
completed for both adapters on a 20-frame MJPEG prefix of the downloaded camera:
each retained observed ID 1, logged source-relative timestamps through
0.633333 seconds and reached EOF. This validates the actual CLI/EOF/log path,
not forklift recall, a physical webcam, a GUI or sustained throughput. Logs:
`outputs/phase3/bytetrack_cli_smoke.jsonl` and
`outputs/phase3/botsort_cli_smoke.jsonl`.

Every added function has a purpose docstring. `tracking.py` owns the adapter and
observation lifecycle; `tracking_evaluation.py` owns GT validation/IoU/global ID
scoring; `tracking_scenarios.py` owns exact-GT generation/rendering;
`tracking_benchmark.py` owns isolated identical-input replay; the two acquisition/
preparation scripts own bounded licensed downloads and traceable 2D-only caches.
The existing benchmark optionally adds tracking and records a canonical input
digest, while the CLI owns presentation, timestamps and resource-safe logging.
