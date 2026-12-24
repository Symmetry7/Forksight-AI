# V1 performance measurements

The isolated 173-frame `0_te11` archival run completed in 21.81 s (7.94 FPS).
Its inclusive stage measurements were: `check_space` 189 calls / 4.04 s,
`used_bytes` 189 calls / 4.02 s, `save_frame` 173 calls / 8.60 s, and
`save_session` 175 calls / 2.78 s. These stages overlap; their totals must not
be added. The new bounded storage-credit path reduces repeated full archive
scans, but no post-change end-to-end speedup has been measured yet.

On 58 sampled frames from the two real development clips, warm PyTorch FP32 CPU
adapter inference had median 52.65 ms and p95 60.33 ms. The experimental ONNX
export had median 40.41 ms and p95 45.62 ms with the same four-thread setting.
Prediction parity passed the script's box/score tolerances on those frames.
This excludes decode, archive and HTTP work. Neither model has an independent
real-world accuracy result; ONNX is not the application default.

Reproduce with `scripts/audit_v2_baseline.py --profile` and
`scripts/benchmark_v2_export.py`. Local detailed records are in ignored
`outputs/v2/benchmarks/` when generated; this repository does not publish
private source footage or checkpoint copies.
