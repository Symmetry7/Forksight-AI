"""Verify completed-frame timing and memory semantics without real GPU hardware."""

from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from factoryshield.metrics import PerformanceMonitor


class MetricsTests(unittest.TestCase):
    """Control clocks and memory samples to check reported values exactly."""

    def test_completed_frame_fps_and_sampled_ram(self) -> None:
        """Include each completed frame, including its final processing time, in FPS."""
        with patch("factoryshield.metrics.psutil.Process") as process:
            process.return_value.memory_info.side_effect = [
                SimpleNamespace(rss=100 * 1024 ** 2),
                SimpleNamespace(rss=120 * 1024 ** 2),
                SimpleNamespace(rss=110 * 1024 ** 2),
            ]
            monitor = PerformanceMonitor()
            with patch("factoryshield.metrics.perf_counter", side_effect=[10.1, 20.3]):
                first = monitor.record_frame(10)
                second = monitor.record_frame(20)
        self.assertEqual(first.completed_frames, 1)
        self.assertAlmostEqual(first.end_to_end_fps, 10)
        self.assertAlmostEqual(second.end_to_end_fps, 5)
        self.assertAlmostEqual(second.elapsed_seconds, 0.4)
        self.assertEqual(second.rss_mb, 110)
        self.assertEqual(second.peak_sampled_rss_mb, 120)
        self.assertIsNone(second.gpu_allocated_mb)

    def test_cuda_memory_is_allocator_memory(self) -> None:
        """Use mocked CUDA counters without claiming total device-memory measurement."""
        torch = MagicMock()
        torch.cuda.memory_allocated.return_value = 20 * 1024 ** 2
        torch.cuda.max_memory_allocated.return_value = 30 * 1024 ** 2
        with patch.dict("sys.modules", {"torch": torch}):
            monitor = PerformanceMonitor("cuda:0")
        torch.cuda.reset_peak_memory_stats.assert_called_once_with("cuda:0")
        self.assertEqual(monitor.snapshot.gpu_allocated_mb, 20)
        self.assertEqual(monitor.snapshot.gpu_peak_allocated_mb, 30)


if __name__ == "__main__":
    unittest.main()
