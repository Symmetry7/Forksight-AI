# Detection architecture and license review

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
