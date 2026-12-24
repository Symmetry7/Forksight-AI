# Dataset research and acquisition

Publisher metadata reviewed 22–23 December 2026. `Unknown` means not verified,
not zero. A hosting site's label does not independently establish copyright,
privacy rights, annotation completeness or image-level provenance. The target
5,000–15,000 images is a planning range, not an achieved corpus size.

| Candidate / publisher | License and access | Size / labels / provenance | Assessment |
|---|---|---|---|
| [LOCO — TUM / Christopher Mayershofer and colleagues](https://github.com/tum-fml/loco) | Publisher CC0-1.0; commercial copyright reuse permitted, preserve attribution | 37,988 images; 5,593 manually annotated, 152,421 boxes across five logistics classes. Forklift count unknown; person is not a labeled class. COCO. Real walking-camera capture across five environments. Archive bytes not verified. | Strong real logistics supplement; annotate every visible person before ordinary two-class use. Mobile viewpoint differs from CCTV. Keep facility/sequence groups; overlap with mirrors likely. Download pending a bounded release plan. |
| [Warehouse Safety — capjamesg, version 3](https://universe.roboflow.com/capjamesg/warehouse-safety-rhspm/dataset/3) | CC BY 4.0; commercial reuse/redistribution require attribution; export API returned 401 without key | 392 images, person/forklift; publisher split 274/79/39. High factory viewpoint. Auto-orient and 640×640 stretch; no export augmentation. Per-class instance counts, original capture provenance and byte size unknown. | First bounded sample approved: ≤300 MiB ZIP / ≤600 MiB extracted. **Not downloaded**: credential-free export unavailable. Do not trust publisher random splits as independent cameras. |
| [Forklift — Mohamed Traore v1](https://universe.roboflow.com/mohamed-traore-2ekkp/forklift-dsitv/dataset/1) | CC BY 4.0; attribution required | 421 images; original split 295/84/42. Auto-orient, no generated augmentations. Original box counts, capture groups, bytes and annotation completeness unverified. | Appearance supplement only after source and person-coverage audit. “Generated version” is an export timestamp, not proof of synthetic image provenance. |
| [keremberke/forklift-object-detection — Hugging Face mirror](https://huggingface.co/datasets/keremberke/forklift-object-detection/blob/main/README.md) | Card CC BY 4.0, attributes Traore | 421 images, COCO; bytes and class totals not independently audited | **Same source as Traore, not 421 additional independent examples.** Its companion README lists person and forklift and images.cv sourcing; completeness and original asset rights still need review. |
| [PhysicalAI SmartSpaces — NVIDIA](https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces) | Publisher CC BY 4.0 | 2026: 28.7 camera-hours, 353 cameras, 33.2M synthetic 2D boxes, ~2.94 TB including depth (~50 GB without). Listed 901 person / 121 forklift are object counts, not per-frame box counts. Predominantly synthetic. | Exceeds laptop budget. Reserve real Warehouse_026/027 for possible future test: 4/7 cameras, 60 s each, video/calibration only; GT withheld. Related Cosmos re-renders must stay grouped. Existing Warehouse_020 already inspected → regression only. |
| [Construction-PPE — Ultralytics](https://docs.ultralytics.com/datasets/detect/construction-ppe) | November release CC BY 4.0; attribution, changes and license link required | Local pinned release: 1,000 images, original 2,443 person / 348 forklift boxes; YOLO, Person ID5 / forklift ID10. Publisher says human-collected + generated. Current page also advertises a 1,012-image addition; do not conflate releases. | Existing baseline only; no re-download or provenance upgrade. Local per-image real/generated counts remain unverifiable. Source-group independence unresolved. |
| [Safe/Unsafe Behaviours — Önal and Dandıl, Mendeley v1](https://data.mendeley.com/datasets/xjmtb22pff/1) | CC BY 4.0; publisher describes company/employee permission | 691 real production CCTV clips; behavior classes rather than exhaustive object/ID labels. Two IP camera views; total download bytes and object counts unverified. | Existing 16 clips / 2,658 frames are development. 0_te10/0_te11 related; conservatively keep entire known facility together. No real accuracy without new labels. |
| [Forklift-Dataset — CONTIL](https://universe.roboflow.com/contil-rn9fi/forklift-dataset-kb9y5) | CC BY 4.0 as displayed | 1,606 source images; version/model counts include larger exports. Listed forklift/worker/load and an anomalous class. Box counts, bytes, provenance and viewpoints unverified. | Conditional candidate; audit class taxonomy, original sources and augmentation duplicates. No automatic inclusion. |
| [Forklift — EPP Internship](https://universe.roboflow.com/epp-internship-0rrmj/forklift-gfijl) | CC BY 4.0 as displayed | 1,562 listed images; version 2 lists 3,886. Forklift, person, driver. Counts by class, bytes and capture provenance unknown. | Useful role taxonomy lead; person+driver need explicit mapping while preserving roles. Export inflation cannot be counted as independent diversity. |
| [Forklift and Human — HITSZ](https://universe.roboflow.com/hitsz/forklift-and-human) | CC BY 4.0 as displayed | 1,949 images; actual listed classes `person`, `cart`; other metadata unknown | Not admitted: project title does not establish that `cart` means forklift. |
| [Open Images — Google](https://storage.googleapis.com/openimages/web/download.html) | Annotations CC BY 4.0; image licenses require per-image verification | Large image/box collection; image-level labels and boxable taxonomy are distinct. No verified forklift-box subset/count/bytes established in this audit. | Potential reviewed negative/person diversity, not a claimed forklift corpus. Do not convert image labels to boxes or scrape search images. |
| Kaggle industrial vehicle candidates | No original forklift dataset with a verified downloadable release/license was established by this search. Candidate Saharsh Sinha page was inaccessible. | Counts, sizes, class semantics and provenance unavailable | Not admitted; a Kaggle mirror or library license cannot substitute for source image rights. |
| [TalTech forklift multisensor dataset — Fjodorov et al.](https://data.taltech.ee/records/zmv9c-p1e64) | Inspect record-specific terms before reuse | Real UWB/IMU/fork elevation data, not an established CCTV box corpus | Useful motion-data research lead; not counted toward detector images or independent camera calibration. |

## Practical selection

Start with the approved 392-image Warehouse Safety sample, then a selective LOCO
forklift-containing subset after a byte estimate and approval. Review missing
people, exact/near copies and capture groups before admitting either. Traore and
its Hugging Face copies count as one source. Do not reach a quota by adding mirrors,
adjacent frames or augmented export copies.

The baseline audit measured about 4.61 GiB free before new tooling outputs. Full
NVIDIA downloads do not fit. Keep at least 2 GiB reserved; budget compressed ZIP,
extracted data, prepared copy and cloud bundle separately. No paid service, cloud
upload, data credential or private-media transfer has been used.

## Approved sample access requirement

The anonymous request to `api.roboflow.com/capjamesg/warehouse-safety-rhspm/3/yolov8`
returned HTTP 401, explicitly requiring a key. Download the v3 YOLO export from
the publisher page using your own account, or provide a credential-free export
link. Do not paste an API key into chat or commit it. This authorization covers
only the named bounded sample, not unrelated datasets or external uploads.

With a public export link:

```powershell
.\.venv\Scripts\python.exe scripts/download_v2_sample.py --url "PUBLIC_EXPORT_URL" --output data/raw/warehouse-safety-v3 --source-url "https://universe.roboflow.com/capjamesg/warehouse-safety-rhspm/dataset/3" --license "CC BY 4.0"
```

The downloader rejects oversized archives, unsafe paths, duplicate names and CRC
failure. Downloaded labels stay quarantined until review. It never starts training.
