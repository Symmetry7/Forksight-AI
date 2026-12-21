# Reproducible detector benchmarks

The benchmark compares performance, not detection accuracy. It does not train,
fetch datasets, claim forklift capability for COCO weights, or select a safety
deployment threshold. Use labeled, representative local footage before making
accuracy or deployment decisions.

## Commands

```powershell
# Local YOLO11n/s weights, CPU, 3 isolated repeats per model
.\.venv\Scripts\python.exe scripts/benchmark_models.py --models yolo11n yolo11s --devices cpu --max-frames 100 --warmup 5 --repeats 3

# Explicitly permit only the small pretrained model downloads if needed
.\.venv\Scripts\python.exe scripts/benchmark_models.py --models yolo11n yolo11s --allow-download

# Identical local footage on CPU and CUDA GPU 0 (CUDA-enabled PyTorch required)
.\.venv\Scripts\python.exe scripts/benchmark_models.py --models yolo11n yolo11s --devices cpu cuda:0 --video "C:\videos\warehouse.mp4" --image-size 640 --confidence 0.5 --threads 1 --output outputs/benchmarks/warehouse.json

# Compare custom checkpoints using the same interface and conditions
.\.venv\Scripts\python.exe -m factoryshield.benchmark --models "models\custom.pt" --devices cpu --video "C:\videos\warehouse.mp4"
```

Default input is a deterministic 640 x 480 MJPEG AVI with a moving rectangle,
generated locally and deleted afterward. This synthetic clip exercises decoding,
inference, and drawing; it is not an object-detection dataset. A local video uses
its first `--max-frames` frames, stopping normally if the file is shorter. No
frames are silently skipped or looped to inflate the sample count.

Downloads are disabled in the benchmark unless `--allow-download` is supplied.
Only the built-in `yolo11n[.pt]` and `yolo11s[.pt]` presets can auto-download.
Custom paths must exist. The interactive application retains its previous
automatic first-use pretrained model download behavior.

## Measurement boundaries

- **Prediction latency (ms):** monotonic wall time around the synchronous YOLO
  prediction call and result transfer to CPU. This includes model preprocessing
  and backend postprocessing. CUDA synchronizes before and after prediction,
  even for zero-box results. Model loading, application box filtering, capture,
  and drawing are outside this timer. Report mean, median, and p95 separately.
- **End-to-end FPS:** completed frames divided by accumulated complete-frame
  wall time. Each timer starts before `VideoStream.read()` and ends after
  inference, application filtering, box/label drawing, diagnostic overlay, and
  memory sampling. It includes the final frame's work. It excludes model setup,
  warm-up, file reopening, initial metadata reads, hashing, report serialization,
  and the EOF probe. The benchmark has no GUI, audio, or file output per frame.
  Benchmark bookkeeping between iterations is outside the per-frame timer.
- **RAM RSS (MiB):** the process resident set reported by psutil. The peak is
  the maximum baseline/completed-frame sample, not an OS high-water mark. It
  includes the Python runtime, libraries, model, and frame buffers. Short-lived
  allocation spikes between samples can be missed. RSS is not exclusive memory.
- **GPU memory (MiB):** PyTorch's current and peak CUDA tensor allocations on
  the selected device. Peaks reset after warm-up, retaining live weights in the
  baseline. These exclude CUDA context, driver allocations, allocator reserved
  but unused blocks, and other processes. CPU reports `null`, not zero GPU usage.
- **Phase 1 processing FPS:** the original read-to-read clock remains intact.
  This is retained for compatibility and is distinct from completed-frame FPS.

The live CLI displays the latest completed-frame FPS and memory sample (one
frame behind the current image), plus the current inference latency. The final
summary includes the last frame's work. Live headless mode skips rendering;
the benchmark always draws boxes and overlays. Do not compare those two modes
as though they measure the same work. Live metrics include initial prediction
warm-up; benchmark metrics exclude the requested number of warm-up calls.

## Repeatability and isolation

Every model/device/repeat runs in a fresh Python child process. All models read
the same video bytes, starting at frame 1 after warm-up on the first frame.
The default is batch 1, FP32, confidence 0.5, IoU 0.7, at most 300 boxes,
640-pixel inference size, one PyTorch/OpenCV thread, no augmentation, and seed 0.
At least one warm-up call is required to initialize the backend. Thread counts
are reapplied after warm-up because backend initialization can override them;
the report records both requested and effective counts.
Thread environment variables are set before the worker imports PyTorch.
CUDA cuDNN benchmarking is disabled and deterministic convolution selection is
requested. This reduces variability but does not guarantee bitwise results or
identical timings across hardware, drivers, codecs, or operating systems.

The JSON report contains each run's raw frame samples, latency summaries,
completed-frame metrics, memory, target-class availability, model/video SHA-256
identities, package versions, CPU/platform information, CUDA runtime, device name,
thresholds, size, precision, seeds, thread count, warm-up count, and actual frame
count. The model/input hashes let you check that runs used the same artifacts.
Model load/download time is intentionally not a steady-state speed metric.

Default output: `outputs/benchmarks/results.json`. Failures remain explicit
`status: error` entries; the command exits 1 if any worker fails. An unavailable
GPU is a failure, not a successful CPU fallback. Missing input files or invalid
options fail before work begins. No "best model" is automatically chosen from
speed alone. Compare repeated latency distributions and RAM on the target
hardware, then evaluate accuracy on approved labeled footage.

Run comparison jobs sequentially on an otherwise idle machine. Background
inference, unit tests, thermal throttling, and other processes can change results;
record and repeat the run when those conditions differ.

## Function guide

Every function also has a purpose docstring.

| Function | Purpose |
| --- | --- |
| `file_sha256` | Identify exact artifact bytes with bounded memory. |
| `create_synthetic_video` | Create fixed-size, deterministic temporary input. |
| `run_benchmark` | Warm one model and measure a bounded sequence of complete frames. |
| `build_parser` | Define benchmark parameters and defaults. |
| `main` | Validate inputs, isolate each run, and write a JSON report. |
| `PerformanceMonitor.__init__` | Initialize counters and baseline memory. |
| `PerformanceMonitor._sample` | Read process RSS and optional CUDA allocator counters. |
| `PerformanceMonitor.record_frame` | Commit one completed frame to throughput and memory statistics. |
## Phase 3 extension

The existing model benchmark now accepts `--trackers bytetrack botsort` to time
decode, inference, association, histories, trails, overlays and sampled memory.
Detection-only invocation remains supported. Both use identical canonical
detection-input digests; a mismatch returns a failed comparison instead of
claiming identical inputs. Tracker initialization/warm-up is excluded and
identity state resets before measurement. For **tracking-only** replay and
identity metrics, use `scripts/benchmark_trackers.py`, not the reciprocal of
pipeline inference latency. See [Phase 3 conditions/results](phase3-tracking.md).
