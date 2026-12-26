# V2 research status

## Industrial extension delivery — 26 December 2026

V1 remains the best available trained local artifact; no new training or accuracy result exists. CUDA is unavailable (`torch.cuda.is_available() == False`); no authorized cloud GPU or complete expanded reviewed corpus was available. Reproducible YOLO/RT-DETR pilots and 640/960/1280 resolution selection are implemented in `research_training.py`; CPU execution is refused. The selected model must still be based on independent measured industrial performance, not a newer architecture name.

Implemented eleven-class plumbing, class-isolated tracking, visible/cumulative/motion/zone counts, camera-cut reset/invalidation, generalized worker/asset risk, measured convex-zone prediction and worker investigation/floor-map UI. Existing circular-footprint forklift mathematics is regression-tested for exact parity. No extra object class is claimed to be detected by the two-class V1 checkpoint.

Acquired 5,593 authentic LOCO images with pinned annotations covering 5,097 images/151,428 boxes; 496 images lack COCO records and people are not labeled. Source remains quarantined pending completeness/group review. Existing datasets/checkpoints/benchmarks remain intact. [Detailed audit](dataset-research.md).

Produced actual silent 1080p H.264 videos: 142 s technical, 54.97 s social, and full 120 s annotated real multi-view footage. All 3,600 real source frames were analyzed and retained; all remained UNKNOWN without calibration. A real dashboard recording is included. The edit discloses synchronized views and identity resets; no fake collisions, GT metrics or generated industrial scenes were added. MP4s stay local under ignored `outputs/demonstrations/final-2026-12-26/` and were not published.

The matched four-run archival benchmark preserved every track and roughly halved progress writes; total FPS was essentially unchanged. [Measurements](performance-results.md). Actual industrial detection/tracking/collision accuracy, an expanded trained model, reliable 3D overhead prediction and a large continuous multi-equipment CCTV source remain unresolved research requirements, not completed experiments.

The frozen V1 checkpoint is still the production default. V2 has no trained or
evaluated checkpoint, and the reviewed V2 corpus is not yet training-ready. No
real-world detector, tracking or collision-accuracy improvement is claimed.

The local V1 reproduction matched cached post-NMS detections and timestamps on
both 173-frame development clips. At confidence 0.25, forklift detections appeared
in 7/173 frames of `0_te10` and 16/173 frames of `0_te11`. These are detection
availability counts, not recall: the clips lack exhaustive ground truth.

The audit, dataset selection and annotation gates are documented in
[baseline audit](baseline-audit.md), [dataset research](dataset-research.md) and
[dataset quality](dataset-quality.md). [Tracking results](tracking-results.md) use
synthetic ground truth only. [Performance measurements](performance-results.md)
separate inference from archival throughput.

## Reproduction

Run each command with a fresh output directory from the repository root:

```powershell
$env:PYTHONPATH='src'
.\.venv\Scripts\python.exe scripts/audit_v2_baseline.py --output outputs/v2/benchmarks/repeat-01 --profile
.\.venv\Scripts\python.exe scripts/evaluate_v2_cached.py --output outputs/v2/tracking/repeat-01
.\.venv\Scripts\python.exe scripts/inventory_v2_dataset.py --output outputs/v2/dataset_audit/repeat-01
```

Next work requires human verification of complete person and forklift labels,
capture groups, and a genuinely unseen real test source. The selected Warehouse
Safety sample has not been downloaded because its anonymous export requires a
credential. Training and V2 promotion must wait for those gates.
