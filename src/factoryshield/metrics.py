"""Completed-frame throughput and process/GPU memory measurements."""

from dataclasses import dataclass
from time import perf_counter

import psutil


@dataclass(frozen=True)
class MetricsSnapshot:
    """Cumulative frame timings, sampled process RSS, and optional CUDA tensor memory."""

    completed_frames: int
    elapsed_seconds: float
    end_to_end_fps: float
    rss_mb: float
    peak_sampled_rss_mb: float
    gpu_allocated_mb: float | None
    gpu_peak_allocated_mb: float | None


class PerformanceMonitor:
    """Time completed pipeline iterations without changing VideoStream's Phase 1 clock."""

    def __init__(self, device: str = "cpu") -> None:
        """Start fresh counters and sample baseline memory after model loading/warm-up."""
        self._process = psutil.Process()
        self._device = device
        self._torch = None
        if device != "cpu":
            import torch

            self._torch = torch
            torch.cuda.reset_peak_memory_stats(device)
        self._completed_frames = 0
        self._elapsed_seconds = 0.0
        self._peak_rss_mb = 0.0
        self.snapshot = self._sample()

    def _sample(self) -> MetricsSnapshot:
        """Read resident RAM and CUDA tensor memory; sampled RSS is not an OS peak."""
        rss_mb = self._process.memory_info().rss / (1024 ** 2)
        self._peak_rss_mb = max(self._peak_rss_mb, rss_mb)
        gpu_mb = None
        gpu_peak_mb = None
        if self._torch is not None:
            gpu_mb = self._torch.cuda.memory_allocated(self._device) / (1024 ** 2)
            gpu_peak_mb = self._torch.cuda.max_memory_allocated(self._device) / (1024 ** 2)
        fps = (self._completed_frames / self._elapsed_seconds
               if self._elapsed_seconds > 0 else 0.0)
        return MetricsSnapshot(self._completed_frames, self._elapsed_seconds, fps,
                               rss_mb, self._peak_rss_mb, gpu_mb, gpu_peak_mb)

    def record_frame(self, started: float) -> MetricsSnapshot:
        """Count a fully processed frame, including read, inference, rendering, and GUI wait."""
        self._completed_frames += 1
        memory = self._sample()
        self._elapsed_seconds += max(0.0, perf_counter() - started)
        self.snapshot = MetricsSnapshot(
            self._completed_frames, self._elapsed_seconds,
            self._completed_frames / self._elapsed_seconds if self._elapsed_seconds else 0.0,
            memory.rss_mb, memory.peak_sampled_rss_mb,
            memory.gpu_allocated_mb, memory.gpu_peak_allocated_mb,
        )
        return self.snapshot
