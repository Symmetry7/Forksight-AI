# V1 performance measurements

The isolated 173-frame `0_te11` archival run completed in 21.81 s (7.94 FPS).
Its inclusive stage measurements were: `check_space` 189 calls / 4.04 s,
`used_bytes` 189 calls / 4.02 s, `save_frame` 173 calls / 8.60 s, and
`save_session` 175 calls / 2.78 s. These stages overlap; their totals must not
be added. The new bounded storage-credit path reduces repeated full archive
scans, but no post-change end-to-end speedup has been measured yet.

## Storage-credit verification, 26 December 2026

The earlier no-post-change-measurement statement above is a historical snapshot.
A fresh run of
`$env:PYTHONPATH='src'; .\.venv\Scripts\python.exe scripts/audit_v2_baseline.py --output outputs/v2/benchmarks/hardening-isolated-2026-12-26 --profile`
completed the 173-frame `0_te11` archive in **14.756 s (11.731 FPS)**.
This includes cold model startup, decode, inference, tracking, experimental
motion/risk, JPEG/JSON and SQLite persistence; it excludes HTTP and the frontend.
No other test or benchmark was running during this measurement. Both development
clips reproduced the cached predictions and timestamps exactly; checkpoint bytes
were unchanged. All 173 archival frames remained UNKNOWN without calibration.

Inclusive stages: `check_space` 189 calls / 58.10 ms, `used_bytes` 3 calls /
17.88 ms, `save_frame` 173 calls / 3,272.43 ms, `save_session` 175 calls /
1,417.91 ms. These timings overlap and must not be added. Compared with the
earlier 21.81 s observation, the current measured throughput is higher, but
different machine load and archive contents prevent attributing the entire
difference to storage credit. This single short development clip is not a
sustained-workload or real-world accuracy benchmark. Remaining writes dominate
the persistence budget; no SQLite redesign was introduced in this pass.

Local evidence: `outputs/v2/benchmarks/hardening-isolated-2026-12-26/manifest.json`
and `archive-profile.json`. An earlier overlapping test/profile run is retained
separately under `hardening-2026-12-26/` and is not the isolated result above.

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
