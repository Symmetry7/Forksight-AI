# Phase 3.1: bounded confidence / resolution diagnostic

This is a diagnostic experiment, not a new runtime phase. No training,
downloads, tracking redesign, calibration, speed estimation or collision logic
is involved. Production capture/detection/tracker defaults are unchanged.

## Reproduce

From `C:\Users\KIIT\FactoryShield`, using the existing environment and files:

```powershell
.\.venv\Scripts\python.exe scripts/diagnose_phase3_1.py --output outputs/phase3_1_repeat
.\.venv\Scripts\python.exe -m unittest tests.test_diagnostics tests.test_benchmark -v
```

The output directory must not already exist. The runner verifies local model,
video and annotation hashes; it does not fetch missing inputs. It uses the
existing trained `models/factoryshield_phase2e_best.pt`. Offline mode, disabled
external logging and workspace-local Ultralytics settings are enforced.

## Predeclared bounds and split

`outputs/phase3_1/plan.json` is written before any new inference or tuning.

- Calibration: existing Camera0000 source frames **0–299**, 30 FPS, with the
  Phase 3 cached 640px detections. Only the 960px calibration cache is new.
- Evaluation: Camera0000 source frames **900–1199** at both resolutions.
  Frames 300–899 form a 20-second temporal guard gap. Consecutive frames are
  decoded without seeking or dropping frames, preserving GT alignment.
- Independent sequences are **not available**: both downloaded cameras show
  the same synchronized synthetic warehouse. These windows share scene and
  object identities. A temporal gap does not establish scene independence.
  Evaluation is a same-scene temporal diagnostic, not an independent test.
  Calibration was already examined in Phase 3. Training-scene independence
  remains unverified. Real-world metrics remain **unavailable**.
- Exactly two nominal long-side inference sizes: **640 and 960**. Original
  decoded frames stay 1920×1080. Ultralytics rectangular letterboxing/padding
  applies; these are not promises of square network inputs.
- Detector floors: **.1, .2, .3, .5**, filtered from each size's floor-.1
  post-NMS cache. No inference about scores below .1 is possible; NMS is not
  rerun or undone. All use FP32, batch 1, class filtering, IoU NMS .7, max 300.
- Tracker profiles `(low, high, new-track)`: baseline **(.1,.5,.6)**,
  moderate **(.1,.3,.35)**, relaxed **(.1,.15,.2)**. Match .8,
  buffer 30 processed frames, history 90; score fusion enabled.
- Both ByteTrack and BoT-SORT see identical filtered inputs, with ReID and
  GMC disabled. There are exactly **24 calibration combinations per size**.
- Selection: maximize calibration **tracked per-class macro-F1** (equal
  person/forklift weight), then overall IDF1, then fewer FP. Ties prefer
  ByteTrack, higher detector floor, then higher birth threshold. This is an
  explicit experimental objective, not a safety-certified operating point.
  `frozen_selection.json` is saved before evaluation caches are prepared or
  scored. Evaluation compares only each frozen choice and the baseline.
- At most **900 new accuracy-inference frames**, plus **720 timed frames**
  (three candidates × two repeats × 120 frames) and 45 excluded warmups.
  No adaptive extensions, additional sweeps or retuning on evaluation results.

## Metrics and timing boundaries

Detector precision/recall/F1/FP count use class-aware one-to-one IoU ≥ .5
assignment, maximizing match count before IoU. Duplicate detections count as
FP. These metrics are separate from tracker-output precision/recall: a tracker
can suppress candidate detections or delay births. Tracker metrics use the
existing Phase 3 CLEAR-style continuity matching and sequence-global IDF1
implementation, with ID switches and fragmentation retained. It is not official
MOTChallenge/TrackEval scoring and has no ignore-region preprocessing. Undefined
precision (no predictions) is `null`, not a fictitious perfect score.

Forklift diagnostics include confidence quantiles/histogram, matched/unmatched
scores, visible width/height/area, projected short side and size-binned recall.
Every positive-area GT is retained, including 1-pixel-wide visible boxes. Size
uses publisher *visible* boxes, not full/amodal extents; it cannot by itself
prove physical distance, occlusion fraction or true forklift dimensions.
Nominal projected dimensions scale by image-size / 1920 before stride padding.
Small/medium/large bins use projected sqrt(area) <32 / 32–96 / ≥96 pixels.

Accuracy replay has no detector or video cost. Its speed is **not** CPU pipeline
FPS. End-to-end benchmarks rerun actual inference on evaluation frames 900–1019
with each selected configuration and the 640 baseline. Two fresh-process
repetitions alternate candidate order, four Torch/OpenCV threads, seed 0.
Model construction, skipped-frame decoding, five warmups and scoring are
excluded; tracker state is reset before timing. Measured work includes decode,
preprocess/forward/NMS, detection-input hashing, tracking/history, box/trail
rendering, overlay and sampled RSS. No GUI, encoding or frame dropping.
Hashes must match the exact accuracy-cache prefix at that candidate's floor.
Inference latency includes preprocessing/NMS, not just neural-network forward.
FPS pools total frames / total loop seconds, not mean instantaneous FPS.
RSS is sampled process memory, not an OS peak or model-only allocation.

The two short runs are workload measurements, not long-term throughput or
statistical confidence intervals. They do not establish 30-FPS real-time safety
performance. Higher resolution costs cannot be inferred from cache replay.

## Artifacts and function purposes

- `plan.json`: bounds, split, selection rule, protected prior-artifact hashes.
- `calibration.json`: all 48 configuration results and forklift distributions.
- `frozen_selection.json`: calibration-only chosen candidates and calibration hash.
- `evaluation.json`: frozen/baseline detector and tracker metrics per class.
- `calibration_960/`, `evaluation_640/`, `evaluation_960/`: new caches, provenance,
  annotation conversion counts and side-by-side GT/detection alignment previews.
- `*_repeat*.result.json`: raw timings, settings, hardware, input hashes, memory.
- `summary.json`: pooled timings, exact cache agreement and preservation checks.

`factoryshield.diagnostics` keeps analysis separate from runtime adapters.
`validate_cache_pair` enforces matching provenance, GT and source-frame alignment
across resolutions. `filtered_sequence` enforces censoring; `spatial_matches` supplies detector-only
assignment; `precision_recall` handles empty support; `detector_metrics` scores
class-wise boxes; `distribution` and `forklift_diagnostics` summarize scores and
sizes. `evaluate_configuration` reuses existing trackers/evaluator;
`calibration_sweep` fixes the grid; `selection_key`/`select_configuration` freeze
calibration choices; `cached_digest` links timed inference to accuracy inputs.
The runner's `read_json`, `subprocess_checked`, `inference_cache`,
`benchmark_worker` and `main` respectively read evidence, isolate serial jobs,
reuse the verified GT converter, time a frozen candidate, and enforce staged
calibration/evaluation. Every function has a purpose docstring.

The existing preparation script now accepts optional start-frame/image-size
arguments; its default prefix/640 behavior is retained. The existing benchmark
function accepts optional tracker configuration and start-frame arguments;
default benchmark behavior is retained. No production CLI threshold defaults
or tracker association algorithms change. Prior Phase 3 files, downloaded
source footage/GT and weights are hashed before and after the experiment.

## Measured findings (this machine)

Completed once on the Ryzen 7 8840HS CPU, FP32, four threads. All six timed
detection digests match their accuracy-cache prefixes. All 56 prior Phase 3
files, both downloaded videos, publisher GT and custom weights remain unchanged
(before/after SHA-256). Cross-resolution GT, source-frame, timestamp and weight
alignment also passes `cache_alignment_verification.json`.

### Forklift confidence and size

| Window / size | Candidate boxes at floor .1 | Confidence median / p90 / max | Valid matches at IoU .5 |
|---|---:|---:|---:|
| Calibration / 640 | 356 | .122 / .149 / .180 | 0 |
| Calibration / 960 | 415 | .290 / .348 / .387 | 0 |
| Evaluation / 640 | 150 | .113 / .127 / .149 | 0 |
| Evaluation / 960 | 572 | .290 / .338 / .402 | 0 |

**The low-confidence candidates are not recovered forklifts:** every forklift
candidate in these two windows is unmatched at the declared IoU. Higher scores
at 960 do not establish better forklift accuracy. The inspected calibration
frame-150 preview shows large shelving regions labeled forklift, far from the
tiny GT boxes. This is representative visual evidence, not a manual assertion
about every candidate. The Phase 3 hypothesis that conservative tracker births
alone explain the missing forklifts is therefore insufficient: raw detector
localization/classification already fails on this sample.

Calibration contains 600 visible forklift boxes from only two IDs, source
width 1–43px (median 13), height 8–87px (median 21.5). Half have projected short
side below one pixel at **both** tested sizes. All 600 are in the projected
small bin; recall is zero. Evaluation has 498 visible boxes, width 1–98px
(median 32), height 1–150px (median 57). At 640, small/medium counts are 388/110;
at 960 they are 339/159. Recall stays zero in every populated size bin, including
the medium bin. Subpixel size is a contributing difficulty, **not a complete
explanation**. There are no large-bin targets to evaluate. Zero-area conversion
exclusions number 4 in calibration and 38 in evaluation, identical across sizes;
they are logged, not silently reannotated. No positive-area box was discarded.

### Calibration threshold comparison

All values below are **overall tracking IDF1 (%)**, not detector accuracy or FPS.
The complete 48 rows, including both trackers for every profile, precision,
recall and FP counts, are in `calibration.json`.

| Size | Detector floor | Baseline ByteTrack | Moderate BoT-SORT | Relaxed BoT-SORT | Raw forklift FP |
|---|---:|---:|---:|---:|---:|
| 640 | .1 | 35.54 | 37.31 | 30.00 | 356 |
| 640 | .2 | 34.89 | 36.33 | 29.71 | 0 |
| 640 | .3 | 33.90 | 35.49 | 29.50 | 0 |
| 640 | .5 | 32.48 | 32.73 | 32.73 | 0 |
| 960 | .1 | 28.41 | 25.97 | 25.47 | 415 |
| 960 | .2 | 28.21 | 25.74 | 25.43 | 309 |
| 960 | .3 | 28.30 | 26.29 | 26.08 | 178 |
| 960 | .5 | 26.95 | 27.13 | 27.13 | 0 |

The predeclared macro-F1 rule selects **BoT-SORT / moderate / detector .1** at
both sizes. At 640 its person F1 is 52.60%, versus baseline 50.49%; at 960,
49.30%, versus 47.80%. All forklift F1 values are zero, so the primary objective
cannot reward any genuine forklift recovery; the small person-F1 gain can win
despite additional forklift FP. At 960 moderate produces 209 tracked forklift
FP in calibration; relaxed produces 240. This exposes a limitation of the
selection objective rather than justifying lower births. At 640 even relaxed
birth .2 exceeds all observed forklift candidate scores. No extra threshold
sweep was added after seeing these results.

### Untuned evaluation: detection only

Evaluation support is **1,316 person boxes + 498 forklift boxes** over 300
frames, seven person IDs and two forklift IDs. Detector floor is .1 for both
frozen choices and the baseline.

| Size | Class | Precision % | Recall % | TP | FP | FN |
|---|---|---:|---:|---:|---:|---:|
| 640 | Person | 49.09 | 43.16 | 568 | 589 | 748 |
| 640 | Forklift | 0 | 0 | 0 | 150 | 498 |
| 960 | Person | 86.36 | 56.76 | 747 | 118 | 569 |
| 960 | Forklift | 0 | 0 | 0 | 572 | 498 |

### Untuned evaluation: tracking outputs

`—` means precision is undefined because no tracks were output. FP counts are
frame detections, not unique physical objects. B640/B960 are baseline ByteTrack;
S640/S960 are the calibration-frozen moderate BoT-SORT choices.

| Configuration | Class | Precision % | Recall % | FP | IDF1 % |
|---|---|---:|---:|---:|---:|
| B640 | Person | 78.78 | 37.23 | 132 | 48.61 |
| B640 | Forklift | — | 0 | 0 | 0 |
| S640 | Person | 68.11 | 39.44 | 243 | 37.44 |
| S640 | Forklift | — | 0 | 0 | 0 |
| S960 | Person | 91.30 | 51.06 | 64 | 57.50 |
| S960 | Forklift | 0 | 0 | 296 | 0 |
| B960 (accuracy only) | Person | 95.25 | 42.71 | 28 | 58.76 |
| B960 (accuracy only) | Forklift | — | 0 | 0 | 0 |

Overall IDF1 is **38.67% B640**, **30.20% S640**, **41.46% S960** and **46.59%
B960**. ID switches / fragmentations are respectively 1/4, 6/6, 12/25 and 1/15.
The calibration winner fails to generalize even across this short same-scene
temporal gap: at 640 it slightly increases person recall but loses precision
and identity stability. At 960 it increases recall but admits false forklift
tracks. These evaluation results were not fed back into thresholds or selection.

### Actual CPU pipeline timings

These are two repeats × 120 **actual inference** frames each, not cache replay.
Quality above uses all 300 evaluation frames; timing uses their first 120.

| Configuration | Pooled FPS | Repeat FPS | Inference mean / p95 ms | Tracker mean ms | Peak sampled RSS MiB |
|---|---:|---:|---:|---:|---:|
| B640 | **15.45** | 15.29 / 15.61 | 55.34 / 61.66 | 1.04 | 443.88 |
| S640 | 14.99 | 15.61 / 14.42 | 57.16 / 66.25 | 1.21 | 445.95 |
| S960 | **9.44** | 9.52 / 9.37 | 94.95 / 104.64 | 1.72 | 463.77 |

B960 is an accuracy-only control; it was **not separately pipeline-benchmarked**
under the predeclared three-candidate budget. Do not assign S960's exact FPS to
B960. Between-repeat noise/background load and thermal conditions were not
experimentally controlled; small tracker-speed differences are not conclusive.

## Recommendation and limitations

**Retain 640px + baseline ByteTrack for CPU research playback**, detector floor
.1, tracker low .1 / high .5 / new .6, with the benchmark's four CPU threads.
It is the most defensible balanced starting point among the three directly
timed candidates: 15.45 FPS, no false forklift tracks in this evaluation and
better identity stability than the calibration-selected 640 setting. This is a
practical conservative recommendation, **not** a declaration that it maximizes
every quality metric or that thresholds were newly optimized on evaluation.
The existing default remains unchanged. Do not use the raw .1-confidence
detector overlay as proof of valid forklift detections.

960px improves person detection on the evaluation window and provides a
person-accuracy/slower-throughput alternative, but the timed selected setting
loses about 39% throughput against B640 and creates 296 false forklift track
observations. B960's stronger accuracy-only result is useful evidence, not a
measured FPS claim. Neither resolution repairs forklift detection. Lowering
tracker births is **not recommended as a forklift fix** on this evidence.

**No tested setting is suitable for forklift safety monitoring:** forklift
recall and IDF1 are zero in both windows, and none reaches the source's 30 FPS.
Do not deploy this prototype as a safety system. Synthetic rendering/domain
shift, visible-box annotation conventions, small/occluded objects, correlated
frames, only two forklift IDs, no independent scenes/real GT, unverified
training provenance and the limited threshold grid prevent broad conclusions.
Metrics at IoU .5 are sensitive to a few pixels on tiny boxes. These findings
do not establish the causes of all misses or performance on real CCTV.

No dataset was downloaded, model retrained, data uploaded or new phase added.
All **156 unit tests pass**, including 12 new tests for matching cardinality,
class errors/duplicates, empty predictions, cache-floor boundaries, subpixel
geometry, fixed sweep size, calibration-only ranking, digest linkage,
cross-resolution alignment, custom profiles and offset-window timing.
`pip check` and compilation pass. No GPU, webcam or interactive GUI success is
claimed. Detailed test output is in `outputs/phase3_1/tests.txt`.
