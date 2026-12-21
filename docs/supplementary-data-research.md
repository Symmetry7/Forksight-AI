# Supplementary warehouse data and independent-footage research

Checked **2026-12-20**, using publisher repositories, dataset cards, papers and
license documents. Only web metadata was read: **no supplementary dataset,
annotation archive, video or large image collection was downloaded**. Firecrawl
CLI was unavailable, so the available web tool was used. No external code was reused.

“Verified license” below means the named publisher displays that license for the
dataset, not that every underlying asset's ownership or every annotation has been
independently certified. A public model score does not establish annotation
reliability. Pin a revision, inspect the actual downloaded notices and audit a
small approved sample before admission.

## Candidates

| Candidate | Publisher evidence and license | Annotation readiness and limitations | Proposed role |
| --- | --- | --- | --- |
| [capjamesg Warehouse Safety](https://universe.roboflow.com/capjamesg/warehouse-safety-rhspm) | Publisher lists 392 images, person/forklift, factory bird's-eye viewpoint and **CC BY 4.0**. | Excellent stated viewpoint fit. Per-image real/generated provenance, independent video groups and exhaustive annotation review are not documented on the inspected page. Its model scores are not evidence of clean splits. | First candidate for a small approved annotation/provenance audit; not yet a trustworthy real test set. |
| [Mohamed Traore Forklift v1](https://universe.roboflow.com/mohamed-traore-2ekkp/forklift-dsitv/dataset/1) | Version-specific publisher page declares **CC BY 4.0**, 421 images: 295 train / 84 validation / 42 test; auto-orientation and no exported augmentation. | Underlying capture/source-group provenance and independent label QA are unresolved. “Generated version” on Roboflow is an export date, not proof images are synthetic. Person coverage must be checked before two-class use. | Possible supplemental appearance diversity, conditional on fresh audit and grouped re-splitting; do not automatically trust its test split. |
| [LOCO, TUM](https://github.com/tum-fml/loco) | Original repository describes real, walking-camera capture in five logistics environments and manually annotated COCO boxes. Current README: 37,988 images, 5,593 annotated; forklifts and other logistics objects. [License file: **CC0-1.0**](https://github.com/tum-fml/loco/blob/main/LICENSE). | Stronger capture/manual-label evidence, but **person is absent** from the five-class ontology and viewpoint is not fixed CCTV. All visible people need review/annotation before two-class training. Paper/repository totals differ, so pin the actual release. | Candidate for a curated real forklift extension, not a drop-in two-class corpus. |
| [NVIDIA PhysicalAI-SmartSpaces](https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces) | Official card declares **CC BY 4.0**. Most scenes are synthetic; the card explicitly identifies 2026 test `Warehouse_026` and `Warehouse_027` as real captures (4/7 cameras), first 60 seconds per camera, 1080p/30 FPS. | Synthetic scenes have 2D/3D annotations. **Real-scene ground truth is withheld**: videos/calibration do not supply a ready labeled detector test. The card documents related re-renderings, which must remain grouped. | Best identified public, publisher-documented real warehouse CCTV **test-footage candidate**, after small selective acquisition approval and independent two-class annotation. Never download the full multi-terabyte corpus by default. |
| [Önal–Dandıl Safe and Unsafe Behaviours v1](https://data.mendeley.com/datasets/xjmtb22pff/1) | Original Mendeley record: **CC BY 4.0**, 691 production-facility security-camera clips; two IP cameras, 39-day collection, 1920×1080/24 FPS, with company/employee permissions described. | Strong original real-capture account. Published labels describe eight behaviours, not established exhaustive person/forklift boxes. Single-site/two-view diversity is limited. | Second real industrial CCTV test candidate, requiring fresh object-box annotation and clip/session grouping; not an empty-scene guarantee. |

## Selection and independent test policy

Do **not** choose one source as simultaneously training supplement and independent
test on the basis of a random frame split. Keep NVIDIA's named real test captures
test-only if acquired; keep every camera/view from each scene together. Assess
availability and extent of the required visible classes before adopting them.
Reserve the Mendeley source as an alternative held-out industrial source, or keep
its entire facility separate from any training footage. It is not a generic
warehouse-only corpus.

“Independent” here is a proposed locked-source protocol, **not a verified claim
of disjointness from the current unknown-provenance Construction-PPE images or
from pretrained-model exposure**. After approval, compare hashes, near copies,
scene appearance and publisher source records before certification. Do not use
test footage to invent augmentations, choose thresholds or mine training examples.

The preferred final test remains consented footage from a deployment facility
absent from training/validation. Collect ordinary authorized operations; do not
stage unsafe interactions. Require a written right-to-use record, camera/site/
session/video identities and two-reviewer exhaustive object annotations. A public
video page or YouTube availability alone is not reuse permission.

## Empty and forklift-only coverage

None of the inspected metadata proves that a ready annotated, independent real
**empty warehouse** cohort is available. Request a bounded licensed sample or
authorized site capture containing normal empty aisles, parked forklifts without
visible people, both classes, person-only scenes and non-forklift equipment.
Coverage is an acquisition requirement, not an invented dataset statistic.
Keep continuous footage as well as sampled frames so false-positive frames per
minute can be measured without implementing tracking.

## Candidates not promoted

[AI City Challenge 2023 Track 1](https://www.aicitychallenge.org/2023-data-and-evaluation/)
contains both warehouse and synthetic indoor people footage. Its linked
[2023 dataset agreement](https://www.aicitychallenge.org/wp-content/uploads/2023/01/Dataset-License-AIC2023-12Jan2023.pdf)
restricts post-challenge use to non-commercial academic purposes and restricts
redistribution. Do not assume a newer CC BY card applies retroactively to that
release. It is also people-focused, not an established two-class forklift set;
we do not import or relicense it.

Do not substitute a third-party LOCO mirror's license for the original publisher's
notices, or label all NVIDIA scenes real based on their realistic appearance.

## Acquisition gate before any future download

1. Choose exact source/revision, license/attribution and intended train/test role.
2. Obtain approval for named files and a bounded byte/disk budget. Current local
   disk headroom is limited; a full synthetic corpus is unsuitable here.
3. Retain downloaded notices and source/capture metadata; record file hashes.
4. Check both classes exhaustively, visible versus amodal conventions, small
   objects, negative scenes, scene/video groups, duplicates and overlap with all
   existing sources. Uncertain assets stay quarantined, not unlabeled background.
5. Freeze the test manifest before model selection; maintain unknown provenance
   as unknown and report unavailable class/slice metrics as unavailable.

CC BY requires attribution, a license link and identification of adaptations;
it does not guarantee privacy/other permissions. See the
[Creative Commons deed](https://creativecommons.org/licenses/by/4.0/).
This is a technical source/terms inventory, not legal clearance for deployment.
