"""Offline integration coverage for real Phase 4–6 composition, safe API controls and video resource ownership."""

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from factoryshield.dashboard_api import SessionConfig, create_app
from factoryshield.dashboard_pipeline import ResearchPipeline, source_catalog
from factoryshield.dashboard_service import DashboardService, empty_snapshot, unknown_snapshot
from factoryshield.detection import Detection, DetectionResult
from factoryshield.tracking import Position, TrackedObject, TrackingResult


class FixedDetector:
    """Return repeatable boxes without loading/downloading model weights."""

    def __init__(self, *arguments):
        """Accept the existing detector factory signature for dependency injection."""
        self.arguments = arguments

    def detect(self, frame):
        """Produce two class-separated observations with a measured-latency test fixture."""
        return DetectionResult((Detection("pedestrian", .9, (10, 10, 30, 70)),
                                Detection("forklift", .95, (80, 20, 150, 90))), 2.5)


class FixedTracker:
    """Retain deterministic per-class IDs to verify API serialization and pixel-only gating."""

    def __init__(self, *arguments):
        """Start an independent tracker fixture for every new dashboard session."""
        self.arguments = arguments

    def update(self, detections, frame_number, timestamp_s):
        """Return consecutive session-local IDs with timestamped pixel positions, not metric coordinates."""
        tracks = tuple(TrackedObject(index, item.label, item.confidence, item.box,
            (Position(frame_number, timestamp_s, (20, 40)),)) for index, item in enumerate(detections, 1))
        return TrackingResult(tracks, (), (), 0.5)


def wait_for(service, predicate, timeout_s=4):
    """Wait for an observable worker state with a bounded deadline instead of relying on a fixed sleep."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        state = service.snapshot()
        if predicate(state):
            return state
        time.sleep(.01)
    raise AssertionError(f"Worker condition not reached: {service.snapshot()}")


class SimulationIntegrationTests(unittest.TestCase):
    """Exercise actual homography, causal motion and risk with no detector or dataset dependency."""

    def setUp(self):
        """Create a deterministic zero-noise baseline session."""
        self.pipeline = ResearchPipeline(SessionConfig().model_dump(), Path.cwd(), {})

    def tearDown(self):
        """Release all session resources even if a numeric assertion fails."""
        self.pipeline.close()

    def test_warmup_is_unknown_then_motion_and_forecasts_are_measured(self):
        """Require history before velocity, then recover the known crossing speed through the real modules."""
        initial = self.pipeline.step()
        self.assertEqual(initial["risk"]["level"], "UNKNOWN")
        self.assertIsNone(initial["objects"][0]["speed_m_s"])
        for _ in range(10):
            state = self.pipeline.step()
        self.assertAlmostEqual(state["objects"][0]["speed_m_s"], .6, places=5)
        self.assertEqual([item["horizon_s"] for item in state["objects"][0]["predictions"]], [.5, 1, 2, 3])
        self.assertNotEqual(state["risk"]["level"], "UNKNOWN")
        self.assertIsNone(state["metrics"]["inference_ms"])
        self.assertIn("SIMULATED", state["provenance"])
        self.assertEqual(cv2.imdecode(np.frombuffer(self.pipeline.jpeg, np.uint8), cv2.IMREAD_COLOR).shape[1], 960)

    def test_uncalibrated_simulation_withholds_all_metric_estimates(self):
        """Turning off calibration must not retain a previous simulated map or numeric risk."""
        config = SessionConfig(calibration_enabled=False).model_dump()
        with_pipeline = ResearchPipeline(config, Path.cwd(), {})
        try:
            for _ in range(15):
                state = with_pipeline.step()
            self.assertFalse(state["calibrated"])
            self.assertEqual(state["risk"]["level"], "UNKNOWN")
            self.assertTrue(all(item["position_m"] is None and not item["predictions"] for item in state["objects"]))
        finally:
            with_pipeline.close()

    def test_occlusion_is_unknown_and_predictions_are_not_observations(self):
        """Retain a missing synthetic identity while rejecting coasting as reliable current evidence."""
        pipeline = ResearchPipeline(SessionConfig(scenario="occluded_crossing").model_dump(), Path.cwd(), {})
        try:
            states = [pipeline.step() for _ in range(34)]
            missing = states[-1]
            person = missing["objects"][1]
            self.assertFalse(person["observed"])
            self.assertEqual(person["observed_path"][-1]["timestamp_s"], 2.9)
            self.assertEqual(missing["risk"]["level"], "UNKNOWN")
            self.assertEqual(person["predictions"], [])
            self.assertIsNone(person["speed_m_s"])
            self.assertEqual(person["id"], states[0]["objects"][1]["id"])
        finally:
            pipeline.close()

    def test_scenarios_cover_all_risk_levels_and_eof_is_bounded(self):
        """Show known HIGH/CAUTION/LOW/UNKNOWN outcomes with a finite, nonlooping simulation."""
        levels = {self.pipeline.step()["risk"]["level"] for _ in range(61)}
        self.assertTrue({"UNKNOWN", "CAUTION", "HIGH"}.issubset(levels))
        self.assertIsNone(self.pipeline.step())
        pipeline = ResearchPipeline(SessionConfig(scenario="stationary_clear").model_dump(), Path.cwd(), {})
        try:
            state = [pipeline.step() for _ in range(10)][-1]
            self.assertEqual(state["risk"]["level"], "LOW")
            self.assertEqual(state["objects"][0]["speed_m_s"], 0)
        finally:
            pipeline.close()

    def test_noise_seed_is_reproducible_and_excess_bounds_are_unknown(self):
        """Reproduce noisy measurements exactly and exercise the existing risk engine's uncertainty gate."""
        config = SessionConfig(noise_px=1, position_uncertainty_m=1).model_dump()
        first = ResearchPipeline(config, Path.cwd(), {})
        second = ResearchPipeline(config, Path.cwd(), {})
        try:
            for _ in range(15):
                left, right = first.step(), second.step()
            self.assertEqual(left["objects"], right["objects"])
            self.assertEqual(left["risk"]["level"], "UNKNOWN")
        finally:
            first.close()
            second.close()


class VideoIntegrationTests(unittest.TestCase):
    """Use a generated local video and injected detections, never a physical camera or model download."""

    def setUp(self):
        """Create isolated, nonempty local placeholder weights and a tiny valid video fixture."""
        self.directory = TemporaryDirectory()
        self.root = Path(self.directory.name)
        (self.root / "models").mkdir()
        (self.root / "models/factoryshield_phase2e_best.pt").write_bytes(b"not loaded by the detector fixture")
        (self.root / 'configs').mkdir()
        registry = json.loads((Path.cwd() / 'configs/model_registry.json').read_text(encoding='utf8'))
        registry['models'] = [registry['models'][0]]
        registry['models'][0]['sha256'] = hashlib.sha256(b"not loaded by the detector fixture").hexdigest()
        (self.root / 'configs/model_registry.json').write_text(json.dumps(registry), encoding='utf8')
        self.video = self.root / "test.avi"
        writer = cv2.VideoWriter(str(self.video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 120))
        self.assertTrue(writer.isOpened())
        for index in range(6):
            writer.write(np.full((120, 160, 3), index * 20, np.uint8))
        writer.release()
        self.catalog = {"fixture": {"path": self.video, "provenance": "synthetic test video", "label": "test"}}
        self.config = SessionConfig(mode="video", source_id="fixture").model_dump()

    def tearDown(self):
        """Remove only this test's isolated temporary fixtures after captures close."""
        self.directory.cleanup()

    def make_pipeline(self, tracker_factory=FixedTracker):
        """Inject model-free boundaries while preserving the actual Phase 1 capture implementation."""
        with patch("factoryshield.dashboard_pipeline.prepare_offline_runtime"):
            return ResearchPipeline(self.config, self.root, self.catalog,
                detector_factory=FixedDetector, tracker_factory=tracker_factory)

    def test_video_uses_persistent_ids_but_never_inherits_virtual_calibration(self):
        """Verify captured timing, rendered boxes, stable identities, latency and explicit unmetric UNKNOWN."""
        pipeline = self.make_pipeline()
        try:
            first, second = pipeline.step(), pipeline.step()
            self.assertEqual([item["id"] for item in first["objects"]], [item["id"] for item in second["objects"]])
            self.assertAlmostEqual(second["timestamp_s"], .1)
            self.assertFalse(second["calibrated"])
            self.assertEqual(second["risk"]["level"], "UNKNOWN")
            self.assertEqual(second["metrics"]["inference_ms"], 2.5)
            self.assertEqual(second["metrics"]["active_objects"] if "active_objects" in second["metrics"] else len(second["objects"]), 2)
            self.assertTrue(all(item["position_m"] is None and item["speed_m_s"] is None for item in second["objects"]))
            self.assertIn("DETECTED", second["provenance"])
            for _ in range(4):
                self.assertIsNotNone(pipeline.step())
            self.assertIsNone(pipeline.step())
        finally:
            pipeline.close()
        self.assertIsNone(pipeline.stream)

    def test_actual_tracker_adapters_work_with_the_same_synthetic_video(self):
        """Exercise both installed real adapters with identical injected boxes, without a neural model."""
        code = '''
from pathlib import Path
import sys
from unittest.mock import patch
sys.path.insert(0, str(Path.cwd() / "tests"))
from test_dashboard import FixedDetector
from factoryshield.dashboard_pipeline import ResearchPipeline
from factoryshield.dashboard_api import SessionConfig
from factoryshield.tracking import create_tracker
root = Path(sys.argv[1])
catalog = {"fixture": {"path": Path(sys.argv[2]), "provenance": "synthetic test", "label": "test"}}
for name in ("bytetrack", "botsort"):
    config = SessionConfig(mode="video", source_id="fixture", tracker=name).model_dump()
    with patch("factoryshield.dashboard_pipeline.prepare_offline_runtime"):
        pipeline = ResearchPipeline(config, root, catalog, detector_factory=FixedDetector, tracker_factory=create_tracker)
    try:
        first, second = pipeline.step(), pipeline.step()
        assert len(first["objects"]) == 2
        assert [item["id"] for item in first["objects"]] == [item["id"] for item in second["objects"]]
        assert second["risk"]["level"] == "UNKNOWN"
    finally:
        pipeline.close()
'''
        environment = {**os.environ, "YOLO_CONFIG_DIR": str(Path.cwd() / "outputs/phase7/test-ultralytics"),
                       "YOLO_OFFLINE": "true", "YOLO_AUTOINSTALL": "false"}
        result = subprocess.run([sys.executable, "-c", code, str(self.root), str(self.video)],
                                env=environment, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_missing_weights_and_bad_sources_fail_without_downloading(self):
        """Reject unavailable local artifacts before constructing a network-capable detector."""
        (self.root / "models/factoryshield_phase2e_best.pt").unlink()
        with self.assertRaisesRegex(ValueError, 'no automatic download'), patch("factoryshield.dashboard_pipeline.create_detector") as detector:
            ResearchPipeline(self.config, self.root, self.catalog)
        detector.assert_not_called()
        self.assertEqual(source_catalog(self.root), {})

    def test_tampered_legacy_weights_fail_before_detector_creation(self):
        """Legacy video sessions enforce the same registry integrity boundary as CCTV jobs."""
        (self.root / 'models/factoryshield_phase2e_best.pt').write_bytes(b'tampered')
        with self.assertRaisesRegex(ValueError, 'tampered'):
            self.make_pipeline()

    def test_capture_releases_when_initialization_fails(self):
        """Release an opened capture even if its missing FPS makes timestamping unsupported."""
        from factoryshield.video_stream import VideoStream

        stream = VideoStream(self.video)
        stream.source_fps = None
        with patch("factoryshield.dashboard_pipeline.prepare_offline_runtime"):
            with self.assertRaisesRegex(ValueError, "FPS unavailable"):
                ResearchPipeline(self.config, self.root, self.catalog, detector_factory=FixedDetector,
                    tracker_factory=FixedTracker, stream_factory=lambda source: stream)
        self.assertFalse(stream._capture.isOpened())


class ApiIntegrationTests(unittest.TestCase):
    """Verify worker/API interaction and browser safety semantics without opening a camera."""

    def setUp(self):
        """Give every test a fresh service with no active source."""
        self.service = DashboardService(Path.cwd())
        self.context = TestClient(create_app(self.service))
        self.client = self.context.__enter__()

    def tearDown(self):
        """Exercise the same lifespan cleanup used by the running FastAPI server."""
        self.context.__exit__(None, None, None)

    def start_ready(self, **config):
        """Start a real synthetic pipeline and await enough observations for fitted motion."""
        response = self.client.post("/api/session", json=config)
        self.assertEqual(response.status_code, 200)
        return wait_for(self.service, lambda state: state["frame_number"] >= 5)

    def test_idle_and_catalog_do_not_open_a_source(self):
        """Read-only API calls must leave the application explicitly uncalibrated and UNKNOWN."""
        state = self.client.get("/api/state")
        self.assertEqual(state.status_code, 200)
        self.assertEqual(state.json()["risk"]["level"], "UNKNOWN")
        self.assertEqual(state.headers["cache-control"], "no-store")
        self.assertIsNone(self.service._thread)
        self.assertIn("occluded_crossing", self.client.get("/api/catalog").json()["scenarios"])

    def test_pause_resume_stop_invalidate_until_fresh_evidence(self):
        """Frozen values cannot masquerade as current forecasts; stop also releases the worker."""
        self.start_ready()
        paused = self.client.post("/api/control", json={"action": "pause"}).json()
        self.assertEqual(paused["risk"]["level"], "UNKNOWN")
        self.assertFalse(paused["metric_live"])
        time.sleep(.15)
        first = self.client.get("/api/state").json()["frame_number"]
        time.sleep(.15)
        self.assertEqual(first, self.client.get("/api/state").json()["frame_number"])
        self.assertTrue(all(item["speed_m_s"] is None and not item["predictions"] for item in paused["objects"]))
        resumed = self.client.post("/api/control", json={"action": "resume"}).json()
        self.assertEqual(resumed["risk"]["level"], "UNKNOWN")
        wait_for(self.service, lambda state: state["status"] == "running" and state["frame_number"] > first)
        stopped = self.client.post("/api/control", json={"action": "stop"}).json()
        self.assertEqual(stopped["risk"]["level"], "UNKNOWN")
        self.assertIsNone(self.service._thread)

    def test_new_session_clears_preview_histories_and_old_events(self):
        """Mode/scenario resets never expose the old session's frame as evidence of the new source."""
        previous = self.start_ready()
        old_id = previous["session_id"]
        self.client.post("/api/session", json={"calibration_enabled": False, "scenario": "parallel"})
        state = wait_for(self.service, lambda item: item["frame_number"] > 0)
        self.assertNotEqual(old_id, state["session_id"])
        self.assertEqual(self.client.get(f"/api/frame/{old_id}/5.jpg").status_code, 404)
        self.assertEqual(state["risk"]["level"], "UNKNOWN")
        self.assertTrue(all(item["session_id"] == state["session_id"] for item in self.service.events()))

    def test_frame_events_and_json_exports_are_valid_and_local(self):
        """Return actual JPEG bytes and export a deduplicated experimental transition ledger."""
        state = self.start_ready()
        image = self.client.get(state["frame_url"])
        self.assertEqual(image.headers["content-type"], "image/jpeg")
        self.assertTrue(image.content.startswith(b"\xff\xd8"))
        self.client.post("/api/control", json={"action": "pause"})
        before = self.client.get("/api/events").json()
        for _ in range(5):
            self.client.get("/api/state")
        self.assertEqual(before, self.client.get("/api/events").json())
        exported = self.client.get("/api/events/export")
        self.assertIn("attachment", exported.headers["content-disposition"])
        self.assertTrue(exported.json()["experimental"])
        json.dumps(exported.json(), allow_nan=False)

    def test_invalid_inputs_and_cross_origin_mutations_are_rejected(self):
        """Reject path traversal, unexpected capabilities, nonfinite parameters and browser cross-origin commands."""
        for config in ({"mode": "video", "source_id": "../../secret.mp4"}, {"scenario": "unknown"},
                       {"confidence": -1}, {"noise_px": 99}, {"device": "cuda"}, {"image_size": 1000},
                       {"high_ttc_s": 4}):
            self.assertEqual(self.client.post("/api/session", json=config).status_code, 422)
        self.assertEqual(self.client.post("/api/session", json={}, headers={"Origin": "https://untrusted.example"}).status_code, 403)
        self.assertEqual(self.client.get("/api/state", headers={"Host": "untrusted.example"}).status_code, 400)
        self.assertEqual(self.client.post("/api/control", json={"action": "pause"}).status_code, 409)

    def test_stalled_publication_invalidates_metrics_and_is_logged(self):
        """A live thread is not proof of fresh observations; use a controlled clock to trigger staleness."""
        clock = [100.0]
        service = DashboardService(Path.cwd(), clock=lambda: clock[0])
        with service._lock:
            state = empty_snapshot()
            state.update(status="running", mode="simulation", metric_live=True)
            state["risk"] = {"level": "LOW", "reasons": [], "pairs": []}
            service._snapshot = state
            service._last_update = 100
        clock[0] = 102
        stale = service.snapshot()
        self.assertEqual(stale["risk"]["level"], "UNKNOWN")
        self.assertEqual(stale["risk"]["reasons"], ["stale_backend_observations"])
        self.assertEqual(service.events()[-1]["level"], "UNKNOWN")

    def test_ledger_is_bounded_and_fail_closed_does_not_mutate_source(self):
        """Stress transition retention and detached-state semantics without a long experiment."""
        state = empty_snapshot()
        state["risk"] = {"level": "LOW", "reasons": [], "pairs": []}
        frozen = unknown_snapshot(state, "paused")
        self.assertEqual(state["risk"]["level"], "LOW")
        self.assertEqual(frozen["risk"]["level"], "UNKNOWN")
        for index in range(300):
            state["risk"]["level"] = "HIGH" if index % 2 else "LOW"
            self.service._record(deepcopy(state))
        self.assertEqual(len(self.service.events()), 250)
        self.assertEqual(self.service.events()[-1]["event_id"], 300)

    def test_backend_failure_is_visible_unknown(self):
        """Surface initialization failures instead of presenting an empty successful session."""
        def fail(*arguments):
            """Simulate an unavailable capture backend without touching a physical device."""
            raise RuntimeError("capture unavailable in test")

        service = DashboardService(Path.cwd(), pipeline_factory=fail)
        try:
            service.start(SessionConfig().model_dump())
            state = wait_for(service, lambda item: item["status"] == "error")
            self.assertEqual(state["risk"]["level"], "UNKNOWN")
            self.assertIn("capture unavailable", state["error"])
        finally:
            service.close()


if __name__ == "__main__":
    unittest.main()
