# Local CPU benchmark results

Measured on 2026-12-20 using the completed-frame benchmark described in
[benchmarking.md](benchmarking.md). Raw per-frame results are saved locally at
`outputs/benchmarks/phase2_cpu.json` (ignored by Git).

```powershell
.\.venv\Scripts\python.exe scripts/benchmark_models.py --models yolo11n yolo11s --devices cpu --max-frames 30 --warmup 3 --repeats 3 --threads 1 --output outputs/benchmarks/phase2_cpu.json
```

Conditions: identical synthetic MJPEG input, 640 x 480 video, 640-pixel inference
size, FP32, batch 1, confidence 0.5, IoU 0.7, no augmentation, three warm-up
calls, and 30 measured frames per isolated process. Effective PyTorch and OpenCV
thread counts were verified as 1 in all six runs. Models ran sequentially.
RAM includes the worker runtime/libraries/frame buffers as well as weights.

| Model | Repeat | End-to-end FPS | Median prediction ms | p95 prediction ms | Peak sampled RAM MiB |
| --- | --- | --- | --- | --- | --- |
| YOLO11n | 1 | 8.64 | 110.20 | 130.98 | 312.80 |
| YOLO11n | 2 | 8.79 | 110.56 | 116.25 | 312.78 |
| YOLO11n | 3 | 8.76 | 111.49 | 116.43 | 312.13 |
| YOLO11s | 1 | 3.04 | 318.54 | 370.69 | 371.46 |
| YOLO11s | 2 | 2.97 | 325.92 | 364.41 | 371.12 |
| YOLO11s | 3 | 3.12 | 316.88 | 329.21 | 384.74 |

Environment: Windows 11 build 26300, AMD64 Family 25 Model 117 Stepping 2,
16 logical CPUs, approximately 31.3 GiB system RAM, Python 3.13.18,
PyTorch 2.16.0 CPU, torchvision 0.29.2, Ultralytics 8.4.250, OpenCV 5.1.0.95,
NumPy 2.5.5, and psutil 7.2.2.

Artifact identities (SHA-256):

- Synthetic video: `94742108664df41a3529bc73dda073e0d99508c5501fbf8ae8fe7f2f48af650d`
- YOLO11n weights: `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`
- YOLO11s weights: `85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5`

Nano remains the default baseline because it uses less sampled RAM and is
faster on this particular CPU workload. Neither COCO checkpoint has a forklift
class. This is a short synthetic performance check without ground truth, not an
accuracy comparison or evidence that either model meets a safety requirement.
Application defaults may use more CPU threads than this controlled comparison;
do not transfer these numbers to different thread counts, scenes, or hardware.

GPU inference was not measured: the installed PyTorch build is CPU-only and
reports no CUDA devices. GPU selection/synchronization/memory paths are covered
by unit-test mocks. Custom forklift weights and physical webcam/display behavior
were not evaluated. No models were trained and no datasets were downloaded
during that benchmark. The later, separately approved
[Construction-PPE audit](dataset-audit-2026-12-20.md) includes a different,
four-thread inference-only hardware workload; its measurements are not directly
comparable to this synthetic one-thread table.
