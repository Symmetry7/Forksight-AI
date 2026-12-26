# V1 performance measurements

## Matched industrial extension benchmark — 26 December 2026

Fresh alternating runs baseline/current/current/baseline used identical SHA-pinned `0_te11` footage (173 frames), the same V1 checkpoint, 640px FP32 CPU inference, four PyTorch threads and separate fresh archives. Baseline job source is frozen at `827627a5a6f2daa8acb3fbf072b9a2fbc1aafaae`; shared detector, tracker dependencies and store are current for both jobs. Upload validation and HTTP/frontend are excluded; model initialization and all decode/inference/tracking/risk/JPEG/JSON/SQLite writes are included.

| Run | Elapsed s | Complete-job FPS | save_session calls / inclusive ms |
| --- | ---: | ---: | ---: |
| Baseline 1 | 24.0104 | 7.2052 | 175 / 2123.28 |
| Current 1 | 23.9901 | 7.2113 | 82 / 1008.37 |
| Current 2 | 23.7523 | 7.2835 | 81 / 972.55 |
| Baseline 2 | 24.0249 | 7.2009 | 175 / 2129.46 |

All frame IDs/classes/boxes/confidences/observed flags match exactly across all four jobs. Every frame was processed/archived; all assessments remained UNKNOWN. New counts/cut checks/generalized risk add work while progress throttling cuts write calls by about 53%. Throughput is effectively similar on this short clip; **no meaningful end-to-end speedup is established**. The earlier 11.73 FPS observation below had different run conditions and is not the controlled baseline. Concurrent downloads and browser use occurred during parts of this session, so these measurements remain local observations, not stable hardware specifications.

Current inclusive frame persistence totals were 6947.51/6665.12 ms, analyzer 92.46/86.30 ms, incident recorder244.91/241.29 ms, and storage checks122.60/119.36 ms. Nested timings must not be summed. Report: ignored `outputs/benchmarks/industrial-matched-2026-12-26/report.json`.

```powershell
$env:PYTHONPATH='src'
.\.venv\Scripts\python.exe scripts/benchmark_industrial_pipeline.py --source outputs/supplied-cctv-2026-12-22/sources/real/videos/0_te11.mp4 --output outputs/benchmarks/new-matched-run
```

The two new real 60 s NVIDIA 026 camera jobs each processed 1800 frames, taking 195.064 s (9.228 FPS) and 622.192 s (2.893 FPS). Their final inference samples were 51.50/47.44 ms, not averages. They ran before progress throttling, with differing archive/load conditions; do not compare them as an optimization experiment. No calibration or ground-truth accuracy metrics were available. Full source hashes, frame counts and actual elapsed times are in the demonstration manifest. Final MP4 playback is 30 FPS and must not be confused with processing throughput.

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
