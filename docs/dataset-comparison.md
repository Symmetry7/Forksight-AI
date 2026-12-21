# Phase 2B dataset comparison and selection

Initial research date: 2026-12-20. At selection time, only public documentation, release metadata, and the
already installed dataset schema were inspected. No public dataset images or
archives were downloaded, no class counts were measured locally, and no model
was trained. "Unknown" below is an audit requirement, not a favorable score.

**Subsequent approved audit:** the selected archive has now been downloaded and
audited locally. See [measured findings](dataset-audit-2026-12-20.md), which
supersede the initial unknown target counts and generic hardware budgets below.
No model training has started. The table records the evidence available at
selection time; it is not a claim that the archive remains undownloaded.

## Candidates

| Dataset | Coverage and class distribution | Real vs generated | Annotation quality / domain fit | Licensing and decision |
| --- | --- | --- | --- | --- |
| [Ultralytics Construction-PPE, November 2026](https://docs.ultralytics.com/datasets/detect/construction-ppe/) | 1,000 images; 14,863 boxes across 12 classes, including `Person` and `forklift`. Target-class instance counts are not published on the inspected page. | Human-collected and generated images; proportions and complete per-image provenance are not established. | Publisher reports expert-human plus AI-assisted annotation. YOLO boxes, industrial/construction scenes; not exclusively fixed CCTV. No independent quality audit performed here. | Images/annotations declared CC BY 4.0. **Selected initial preparation corpus**, conditional on provenance, class-support, and label review. |
| [Warehouse Safety, capjamesg](https://universe.roboflow.com/capjamesg/warehouse-safety-rhspm) | Project lists 392 images and exactly person/forklift. Per-class instance counts and independent scene counts are not published on the inspected page. Exported version sizes may differ. | Described as bird's-eye factory imagery; capture/generation breakdown is not disclosed. | Closest stated camera/domain match; small source set may contain correlated frames. Published model scores do not establish annotation completeness or clean splits. | Page declares CC BY 4.0. Good candidate for a separately audited real-camera extension; not selected first because provenance/diversity evidence is thinner. |
| [LOCO: Logistics Objects in Context](https://github.com/tum-fml/loco) | README lists 37,988 images, 5,593 annotated, 152,421 boxes across five logistics classes. Forklift is included; person is absent. Exact forklift ratio is not given there. | Real images captured while walking through five logistics environments. | Manual COCO annotations; realistic clutter but moving-camera viewpoint. Not a complete two-class corpus: visible people cannot safely become unlabeled background. | Repository declares CC0-1.0. Consider only after explicit person annotation and environment-based splitting; not the initial corpus. |

Counts refer to the cited publishers' pages, not to a downloaded/audited copy.
LOCO's paper and README report different version totals; a future import must
record its actual release and counts. No source's model mAP is reused as a
ForkSight AI accuracy estimate. None establishes performance on our cameras.

## Why the selection is version-specific

The documentation's November release has `Person` at ID 5 and `forklift` at ID
10. Its embedded platform card now describes a December expansion to 1,012
images, including additional photographs with individual source/license metadata.
We select the pinned November archive, not whichever platform export is newest.
Older 11-class PPE schemas also differ and must not be interpreted using this
recipe. The current archive identity was read from the publisher's
[release API](https://api.github.com/repos/ultralytics/assets/releases/tags/v0.0.0):

- Asset: `construction-ppe.zip`, updated 2026-11-03.
- Size: **647,666,037 bytes**, approximately **618 MiB**.
- SHA-256: `e5817aa9c73f33e525d76ca6bc6af4e4eac9dcea9bcfef1cfd1a71c09fbc1232`.

The recipe rejects a changed archive or extracted files that do not match it.
A mutable download URL is not treated as a version pin by itself.

## Quality and class-distribution acceptance gates

After download approval, inventory the source locally. The audit must establish:

1. Actual person/forklift box counts, negative images, boxes by split and origin,
   resolution/viewpoint variation, and independent source-scene counts.
2. Bounding-box completeness and tightness for both targets, especially occluded
   workers, distant forklifts, reflections, equipment operators, and cropped objects.
3. Verified real/generated provenance and camera/video/scene or generation-template
   groups. Appearance alone is insufficient to certify that an image is real.
4. Duplicate/near-duplicate review across the entire source, not just within the
   publisher's original partitions. Check augmented copies and neighboring frames.
5. Sufficient independent real groups containing both targets for validation/test.
   If provenance or class coverage cannot be established, preparation must stop;
   obtain a better documented real source rather than mark unknown images as real.

The selected corpus is the most defensible starting point under the available
evidence, not a proven deployment dataset. Selection can be revised after the
audit. Do not merge LOCO automatically: person annotations would be incomplete.
Incorrect original labels require a separately reviewed curated revision, with
its own source recipe/archive identity; do not silently edit the pinned source.

## License handling

CC BY 4.0 requires appropriate credit, a license link, and indication of changes;
see [the license deed](https://creativecommons.org/licenses/by/4.0/). Preparation
writes attribution and preserves source/review provenance. Retain any upstream
notices supplied in the downloaded archive. Confirm the actual archive's license
and provenance before using it. Dataset terms do not replace Ultralytics model/
library terms described in [the existing license review](reference-review.md).

## Estimated resources before authorization

These are planning estimates for at most 1,000 source images, 640-pixel input,
50 epochs, batch 8, FP32 training, no image cache, and Windows-safe workers=0.
They are not measured training requirements. Dedupe/provenance review changes
the eventual split sizes; roughly 700–1,000 training images is a budgeting range,
not a promised post-audit count.

| Resource | Preparation | YOLO11n fine-tuning | YOLO11s fine-tuning |
| --- | --- | --- | --- |
| Network | About 618 MiB for the selected archive, after approval | Existing local pretrained weights | Existing local pretrained weights |
| Free disk | Budget **10 GiB** for archive, extracted/prepared copies, audit files, plots, and checkpoints | Included in budget; retain best/last checkpoints | Included in budget; larger model/optimizer checkpoints |
| System RAM | **16 GiB recommended**, process images one at a time | **16–32 GiB recommended** | **16–32 GiB recommended** |
| GPU planning target | Not needed for inventory/deduplication | **8 GiB CUDA GPU** recommended | **12 GiB CUDA GPU** recommended |
| GPU time budget | No GPU computation | Approximately **1–3 hours** on a midrange CUDA GPU | Approximately **2–6 hours** on a midrange CUDA GPU |
| CPU training | Not scheduled | Potentially many hours to days | Potentially many hours to days |

The model family differs in size: [YOLO11 model documentation](https://docs.ultralytics.com/models/yolo11/)
lists roughly 2.6M parameters for nano and 9.4M for small. VRAM/time estimates
allow headroom but are not guaranteed. Reduce batch size explicitly if required,
record the change, and rerun both models under comparable conditions.

For actual budgeting use `epochs × ceil(training_images / batch) × measured_step_time`
plus validation, loading, and checkpoint overhead. At 1,000 training images and
batch 8, 50 epochs contain at most 6,250 optimizer steps. A short training pilot
would itself require training approval. Current PyTorch is CPU-only; CUDA
training has not been verified on this computer. Human provenance/label review
may dominate elapsed preparation time and is not covered by the GPU estimate.

**Authorization update:** download/extraction/auditing is complete after explicit
approval. Training remains unapproved and has not run. Real/generated provenance
and independent holdout groups could not be verified; consult the audit before
choosing a curated data revision or authorizing any training.
