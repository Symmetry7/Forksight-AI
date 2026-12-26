# Detection architecture and license review

## Commit-pinned implementation review — 26 December 2026

The earlier review below is preserved. Public metadata and source text were downloaded for inspection only; no upstream repository was executed and no additional upstream source was copied into the application. Local retrieval hashes/errors are retained under ignored `outputs/industrial-research-2026-12-26/manifest.json`. `scripts/audit_industrial_references.py` reproduces bounded retrieval (three MiB per source file); some moved paths returned 404, and Supervision's current `src/` path was inspected separately.

| Project / revision | Actual source inspected | Assessment and integration decision |
| --- | --- | --- |
| [Construction-Hazard-Detection](https://github.com/yihong1120/Construction-Hazard-Detection), `5f9d955741497a494913177cb0c69aba4d42bce7` | `main.py` | AGPL-3.0. Multiprocess supervision, PostgreSQL/Redis/outbox deployment is broader than this loopback single-worker workstation. Do not import a second backend or copy additional AGPL code while licensing is unresolved. |
| [Jatinh0409 safety monitoring](https://github.com/Jatinh0409/Construction-Site-Safety-Monitoring-System-using-Computer-Vision), `7e6315bcd7e8f8dcd65e32a22e5e44cc59ff2591` | `main.py`, multi-camera and batch entry points | MIT. Configured `SafetyPipeline` orchestration and camera/batch entry points are useful organizational references, not reproduced evidence of forklift accuracy. Existing ForkSight ingestion/jobs already cover the local workflow. |
| [Supervision](https://github.com/roboflow/supervision), `c25ee590c7836aace125947d55087db43b03968b` | `src/supervision/detection/zones/polygon_zone.py` | MIT. Vectorized footprint/mask zone accounting is mature for image-space analytics; it is not calibrated future contact prediction. Reuse existing OpenCV convex geometry and original risk math instead of adding a second tracker/annotation dependency. |
| [nisha572 safety detection](https://github.com/nisha572/ai-construction-safety-detection), `528da773d68ebffa2e4f21510460a394740295f7` | `pipeline.py` | No verified repository license. Detector composition, pixel zones and temporal PPE handling were inspected, not copied. Pixel dimensions are not physical equipment mass or validated collision distance. |
| [ByteTrack](https://github.com/ifzhang/ByteTrack), `d1bf0191adff59bc8fcfeaa0b33d3d1642552a99` | `yolox/tracker/byte_tracker.py` | MIT. High/low confidence association, Kalman prediction and lifecycle management directly fit the existing adapter. Retain installed Ultralytics implementation; add class isolation rather than rewrite association. |
| [BoT-SORT](https://github.com/NirAharon/BoT-SORT), `251985436d6712aaf682aaaf5f71edb4987224bd` | `tracker/bot_sort.py`, `tracker/gmc.py` | MIT. Motion compensation and optional ReID reviewed. Existing adapter remains selectable; no new person ReID weights or facial/individual profiling introduced. |
| [LOCO](https://github.com/tum-fml/loco), `b460ab8c37f09162f0613c7546948c496e1b1628` | README, LICENSE and original COCO labels | CC0-1.0. Authentic logistics data is valuable; acquired bytes reveal fewer annotated records than the headline, no person labels and significant pallet imbalance. Audit before reuse rather than merge incomplete GT. |
| [OC-SORT](https://github.com/noahcao/OC_SORT), `8462e7e729a93ccd3bd995c0a79a890336cb3a0b` | `trackers/ocsort_tracker/ocsort.py` | MIT. Observation-centric association is relevant to occlusion. Do not add an unmeasured third backend without real identity GT; existing two adapters and TrackEval bridge support a future matched comparison. |
| [Norfair](https://github.com/tryolabs/norfair), `e517b4236f6b67a6ecf342f5df1fccb7788dbc54` | `norfair/tracker.py` | BSD-3-Clause. General distance-based matching, hit counters and optional ReID are configurable, but introducing another state/lifecycle contract has no demonstrated benefit for the current box pipeline. Review-only. |

These are source-level architecture/maintainability judgments, not an independently reproduced accuracy leaderboard. Repository stars and README metrics are not selection criteria. Existing regression/TrackEval infrastructure is stronger evidence for this project's adapter behavior than unrelated published construction-PPE metrics. Runtime reuse is limited to the existing OpenCV and installed Ultralytics detector/ByteTrack/BoT-SORT APIs. Original risk math remains, generalized by composition, with exact parity tests. Noncommercial intent does not waive upstream obligations; existing legal compatibility restrictions remain documented in the README and required notices.

Reviewed on 2026-12-20. Only source text and repository metadata were inspected;
no reference repository was executed, no weights were reused, and no dataset
was downloaded. ForkSight AI's implementation is original. Reported reference
metrics below are author claims, not results reproduced by ForkSight AI.

## AisleGuard

Revision: `ff72af6eb7dcc64e77bb6db6bfa65a846a5db338`.

The [README](https://github.com/AayushAswal27/AisleGuard/blob/ff72af6eb7dcc64e77bb6db6bfa65a846a5db338/README.md)
describes a two-class, fine-tuned YOLO11s detector for people and forklifts.
The [training arguments](https://github.com/AayushAswal27/AisleGuard/blob/ff72af6eb7dcc64e77bb6db6bfa65a846a5db338/outputs/reports/training/args.yaml)
record YOLO11s, 640-pixel input, 40 epochs, and GPU 0. Its
[runner](https://github.com/AayushAswal27/AisleGuard/blob/ff72af6eb7dcc64e77bb6db6bfa65a846a5db338/src/tracking/tracker.py)
loads a custom `best.pt` and combines inference with a downstream tracking stage.
ForkSight AI does not implement that downstream stage.

What we learned:

- Forklift recognition depends on appropriate trained classes, not on renaming
  generic vehicle classes in a COCO model.
- Resolve semantic classes by name. Its README describes catching an incorrect
  dataset class-index mapping; class indices cannot safely transfer across models.
- Compare nano and small as candidates. Its reported validation accuracy for a
  fine-tuned small model cannot establish accuracy for our COCO baselines or cameras.
- Keep detection results independent of later pipeline stages. Our detector
  returns boxes and timing only, with no identity or motion history.

License finding: its [LICENSE](https://github.com/AayushAswal27/AisleGuard/blob/ff72af6eb7dcc64e77bb6db6bfa65a846a5db338/LICENSE)
is empty (zero bytes). GitHub metadata reports `NOASSERTION`. This does not supply
usable permission to copy the implementation. No code or weights were reused.

## VIGIL

Revision: `a7157771f69dfac2a411f144e73e30be80eb85f4`.

The [README](https://github.com/shrirag10/VIGIL/blob/a7157771f69dfac2a411f144e73e30be80eb85f4/README.md)
describes interchangeable YOLO/RT-DETR models for pedestrian detection from
forklift-mounted cameras. This is a different viewpoint from ForkSight AI's
fixed CCTV camera. Its
[DetectionEngine](https://github.com/shrirag10/VIGIL/blob/a7157771f69dfac2a411f144e73e30be80eb85f4/VIGIL.py)
uses a registry of weight files and model families, loads a model once, and
protects loading/prediction with a lock. Its actual prediction function requests
CPU, FP32, and a default input size of 320. The frame processor selects class
index 0 as person. The implementation is embedded in a much larger application.

What we learned:

- A common detector interface lets the capture/display code remain independent
  of which model is loaded. Our `Detector` protocol makes that boundary explicit.
- Use the same input size, device, precision, thresholds, and footage for a fair
  model comparison. Descriptions such as fast/slow are not local measurements.
- Keep hardware selection explicit; ForkSight AI validates CUDA requests rather
  than silently running a CPU benchmark when GPU execution was requested.
- Load one model per session. Benchmark models in separate processes to avoid
  mixing their allocations and initialization state.

License finding: the README states MIT, but the reviewed repository tree contains
no LICENSE/COPYING file with full terms and copyright notice; GitHub metadata has
no recognized license. Treat permission as unresolved for source reuse. No code
was copied, including its model registry or engine implementation.

## warehouse-safety-detection

Revision: `593aa592a3e94238f3c08fee170b5ee3bc03e2cc`.

The [README](https://github.com/itsnikhile/warehouse-safety-detection/blob/593aa592a3e94238f3c08fee170b5ee3bc03e2cc/README.md)
describes custom YOLOv8m weights exported to TensorRT FP16 for edge deployment.
The [detector](https://github.com/itsnikhile/warehouse-safety-detection/blob/593aa592a3e94238f3c08fee170b5ee3bc03e2cc/detect.py)
defaults to a local TensorRT engine, invokes CUDA, uses confidence/IoU thresholds,
and assumes fixed indices for worker and forklift. It draws results through the
model's plotting method. Its FPS timer starts after capture and stops before
some drawing/display work, so it is not the full decode-to-display throughput.
Its proximity/zone code is outside our current scope and is not reused.

What we learned:

- Custom industrial weights and their class metadata must travel together.
  ForkSight AI accepts explicit `worker`, `person`, or `pedestrian` labels as
  pedestrian, and only an explicit `forklift` label as forklift.
- Hardware/precision claims do not transfer to our CPU PyTorch baseline. The
  repository's claimed 9 ms/60+ FPS is not evidence of our performance; its engine,
  evaluation footage, and benchmark artifacts are absent from the reviewed tree.
- Define timing boundaries precisely. ForkSight AI reports prediction latency
  separately from completed-frame throughput, including capture and rendering.
- Record RAM and CUDA allocator memory alongside speed before considering
  larger models or future export backends.

License finding: no LICENSE/COPYING file or license declaration was found in the
reviewed tree/README. GitHub metadata has no license. No code, trained model,
class-index mapping, or reported performance result was reused as our own.

## Dependency and model licensing

The reference projects' licenses are distinct from licenses on the libraries
they import and the weights they load. The existing Ultralytics dependency is
distributed under [AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE);
Ultralytics also describes [enterprise licensing](https://www.ultralytics.com/license).
Using its API does not make ForkSight AI or the weights MIT-licensed. Any future
distribution/deployment must address applicable library and weight terms.
Custom weight and dataset permissions must be checked separately when those
artifacts are selected. This change does not choose a license for ForkSight AI
or copy any reference implementation into the repository.

Installed direct-dependency package metadata was also checked: psutil 7.2.2
declares BSD-3-Clause; opencv-python 5.1.0.95 declares Apache 2.0; NumPy 2.5.5
declares BSD-3-Clause plus bundled-component notices; Ultralytics 8.4.250 declares
AGPL-3.0. Retain the installed distributions' full license/notice files when
assessing redistribution; this list does not replace those texts.
