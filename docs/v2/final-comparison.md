# V2 research status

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
