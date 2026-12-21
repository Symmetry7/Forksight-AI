# Supplied CCTV model test — 22 December 2026

## Inputs, integrity and permission scope

Tested the user's approved `Real-Factory-CCTV.zip` and
`Synthetic-CCTV-Test-Set.zip` from Downloads. Original ZIPs and existing
benchmarks/datasets were preserved. No downloads, training or threshold
optimization were performed. Private extraction, SHA-256 manifests, caches,
annotated frames and reports are under `outputs/supplied-cctv-2026-12-22/`.

All extracted entries passed full ZIP reads/CRC checks. Unsafe paths, symlinks,
unexpected types, encryption and excessive expanded sizes are rejected. All
16 real MP4 hashes match the supplied `index.csv`; that establishes consistency
with this index, not an independently published cryptographic authenticity proof.
All **40 videos / 5,346 frames** decoded with consistent dimensions and increasing
OpenCV presentation timestamps. No failed video decode was observed.

- **Real:** 16 clips, 2,658 frames, 1920×1080, approximately 106.49 seconds.
  The source publisher describes production-facility security-camera footage
  from Eskişehir, Türkiye, and lists **CC BY 4.0**. Attribution: Oğuzhan Önal and
  Emre Dandıl (2024), *Video Dataset for Safe and Unsafe Behaviours*, version 1,
  [DOI 10.17632/xjmtb22pff.1](https://data.mendeley.com/datasets/xjmtb22pff/1).
  The archive preserves original filenames; its selection/index are additions.
  Local testing does not imply author endorsement or resolve privacy rights.
- **Synthetic:** eight animations in three related variants: text-free CCTV
  720p/12 FPS (672 frames), CCTV with fictional text (672), and clean 1080p/
  24 FPS (1,344). They are **eight sequences, not 24 independent scenes**.
  The README identifies computer generation, but does not establish asset
  authorship or a redistribution license. Keep these files/screenshots local;
  do not redistribute them or claim independently verified asset provenance.

Real `0_te10` and `0_te11` appear related; their exact temporal gap is unknown.
Trackers reset between files: identity continuity across that gap is not scored.
Scene independence from training data is not established. No calibration/evaluation
split was invented: this is a descriptive evaluation of the supplied selections.

## Frozen model and scoring policy

Used existing `models/factoryshield_phase2e_best.pt` (SHA-256 recorded in every
cache), custom YOLO11n, CPU, four runtime threads, **640 px inference**. Every
frame was inferred once at confidence 0.10; cached post-NMS outputs were filtered
at 0.10, **0.25 primary**, and 0.50. This cannot recover boxes below 0.10 or
reproduce a different NMS policy. No application defaults were tuned from these
test results. Repeat with `scripts/test_supplied_cctv.py`.

Synthetic precision/recall use class-aware one-to-one IoU ≥0.50 matches, pooling
counts within a variant. Both walking pedestrians and seated operators count as
persons. Payload is not a person. Forklift **body-only** boxes are primary;
body+payload union sensitivity is also recorded in the detailed JSON. This
annotation convention can materially change IoU. No mAP or confidence-calibration
claim is inferred from a three-threshold sweep.

ByteTrack consumes the identical 0.10-floor cached detections, with low/high/new
thresholds 0.10/0.25/0.30. It resets per clip. These IDF1 values are **end-to-end
detector-output-plus-tracker accuracy on synthetic GT**, not a tracking-only
oracle-input benchmark. Tracker latency in the report is update-only; decode+
detector throughput and application archival throughput are separate scopes.

## Synthetic accuracy

Primary confidence 0.25; all values below are percentages:

| Variant | Person precision | Person recall | Forklift precision | Forklift recall | Person IDF1 | Forklift IDF1 |
|---|---:|---:|---:|---:|---:|---:|
| CCTV 720p, no text | 57.80 | 59.00 | 91.23 | 75.89 | 54.80 | 80.81 |
| CCTV 720p, fictional text | 61.32 | 60.64 | 91.26 | 74.55 | 60.22 | 79.74 |
| Clean 1080p | 45.23 | 62.39 | 93.41 | 79.09 | 43.76 | 84.94 |

IDF1 uses the separately stated 0.10 detector floor plus tracker bands, not
detector-only filtering at 0.25. Higher *source* resolution here also changes
camera projection, image treatment and frame rate; this is **not** a controlled
640-vs-960 inference-size experiment.

Text-free CCTV threshold sensitivity:

| Confidence | Person TP / FP / FN | Person precision / recall | Forklift TP / FP / FN | Forklift precision / recall |
|---|---|---|---|---|
| 0.10 | 866 / 1,418 / 478 | 37.92% / 64.43% | 548 / 208 / 124 | 72.49% / 81.55% |
| 0.25 | 793 / 579 / 551 | 57.80% / 59.00% | 510 / 49 / 162 | 91.23% / 75.89% |
| 0.50 | 612 / 175 / 732 | 77.76% / 45.54% | 464 / 26 / 208 | 94.69% / 69.05% |

Text-free CCTV tracking had 2 person / 7 forklift ID switches and 19 person /
9 forklift fragments. Short clips and related animations do not establish
warehouse tracking performance. All synthetic tracking outputs explicitly mark
real-world tracking metrics unavailable.

## Real footage: observed failure, not measured recall

The real archive contains **no object boxes, per-frame identities, measured
floor coordinates or independently confirmed collision times**. Consequently
real precision, recall, mAP, IDF1, missed-conflict rates and warning lead time
are **unavailable**. The source behavior classes cannot substitute for these.
Filenames/index labels were not supplied as model features.

At confidence 0.25 the model emitted 2,198 person and 399 forklift boxes across
2,658 frames. These are predictions, not verified correct detections or unique
objects. In the priority encounter, forklift boxes occurred in only **7/173**
frames of `0_te10` and **16/173** of `0_te11`. These are detection-availability
counts, **not recall**; targets have not been exhaustively labeled.

Visual inspection of selected early/middle/late decoded frames confirms an
obvious forklift can be present without a model box. In `0_te10`'s middle frame
the person is detected but the foreground forklift is missed. The synthetic
`clip_02` middle frame includes a person false positive on a yellow bollard,
a detected walker and an undetected seated operator. The supplied synthetic
boxes are shown in pale purple separately from colored model predictions.
This is a qualitative spot check, not a verified manual annotation audit.

**Do not claim successful real collision detection from these clips.** Missed
forklifts and false person detections are a blocking accuracy limitation.

## Performance and application validation

Measured sequential decode+detector throughput was approximately 16.71 FPS on
the real selection and 17.01–17.51 FPS across synthetic variants. This excludes
model load, complete tracking, JSON/cache serialization and per-frame archival.
Sparse preview writes are included. Some early real clips overlapped a separate
regression check; these are observed laptop timings, not isolated CPU capacity
or a matched-config speed recommendation.

Actual browser upload/archival runs are recorded separately in
`outputs/supplied-cctv-2026-12-22/browser/report.json`, with desktop screenshots
at 1920×1080 and 1366×768. The application runs every frame, stores its JSON/JPEG
and exposes immutable replay. Its full archival workflow is substantially
slower than detector-only processing; neither is advertised as camera-rate
real-time industrial performance. Refer to that report for per-session measured
FPS, observed track samples and UNKNOWN frame counts.

| Actual uploaded run | Frames | Archival processing FPS | Observed forklift track samples | UNKNOWN frames |
|---|---:|---:|---:|---:|
| Real `0_te10` | 173 | 3.06 | 0 | 173 |
| Real `0_te11` | 173 | 2.67 | 15 | 173 |
| Synthetic text-free `clip_02` | 84 | 2.48 | 76 | 84 |

These runs use the application's 0.10 detector floor and 0.25/0.30 association
birth bands, not the detector-only primary 0.25 counts above. Track samples are
per-frame predictions, not unique or verified identities. In particular, the
first real encounter had **zero confirmed forklift tracks**. Seeking/restarting
playback preserved stored objects exactly; all three browser runs completed
without JavaScript page errors. Full archival processing is not real-time at
the source frame rate on this laptop.

No measured calibration is available for these cameras. Every uploaded test
frame must therefore remain **UNKNOWN** with metre-based pair measurements
withheld, including frames where both classes are detected. Synthetic scripted
hazard/alert times are not used as independent collision-risk ground truth.
No physical webcam/GPU test, retraining or additional dataset download occurred.

## Practical conclusion

Keep 640 px as the bounded CPU baseline; 0.25 is a descriptive synthetic
precision/recall compromise, not a validated deployment threshold. Do not treat
increased synthetic forklift scores as evidence that real misses are solved.
Next research work would require independently annotated real footage and
measured camera references before scoring real tracking or collision warnings.
No further phase or training is launched by this experiment.
