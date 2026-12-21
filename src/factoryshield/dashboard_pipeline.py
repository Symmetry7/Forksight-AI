"""Thin, offline dashboard sessions composing Phase 1–6 without modifying their implementations."""

from dataclasses import asdict
import os
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from factoryshield.calibration import CalibrationError, FloorCalibration
from factoryshield.collision_risk import CollisionRiskEngine, RiskConfig, RiskObject
from factoryshield.collision_scenarios import pedestrian_missing, scenario_state
from factoryshield.detection import create_detector, draw_detections
from factoryshield.local_runtime import disable_external_logging
from factoryshield.metrics import PerformanceMonitor
from factoryshield.motion import MotionEstimator, project_observation
from factoryshield.tracking import create_tracker, draw_tracks
from factoryshield.video_stream import VideoStream
from factoryshield.virtual_camera import CONTROL_POINTS_M, FLOOR_SIZE_M, VirtualCamera, render_warehouse


LIMITATIONS = (
    "Research prototype, not a safety system. LOW does not mean safe. No vehicle control is connected.",
    "Metric calibration, motion and risk have only synthetic validation; independent real-world metrics are unavailable.",
    "Downloaded NVIDIA warehouse footage is publisher-generated synthetic data, not verified real CCTV.",
    "The Phase 3.1 diagnostic windows had zero forklift recall and zero forklift IDF1; shelving produced false positives.",
    "Phase 6 noisy simulation recorded 175 missed-conflict frames and 1,568 false-warning frames; assumed uncertainty bounds were violated in 12.4% of input checks.",
    "Constant velocity misses turns; occlusion, warm-up and unsupported calibration produce UNKNOWN. Warning lead time is not a protection guarantee.",
    "Simulation IDs are exact scenario identities, not measured tracker accuracy. Video IDs come from the selected tracker with no ReID.",
)


def source_catalog(root: Path) -> dict:
    """Expose only workspace videos explicitly chosen for this demo; never accept arbitrary paths or URLs."""
    candidates = {
        "warehouse_camera_0": ("data/public_tracking/nvidia_warehouse020/Camera_0000.mp4", "NVIDIA warehouse020 / camera 0", "publisher-generated synthetic footage"),
        "warehouse_camera_1": ("data/public_tracking/nvidia_warehouse020/Camera_0001.mp4", "NVIDIA warehouse020 / camera 1", "publisher-generated synthetic footage"),
        "local_demo": ("data/dashboard/demo.mp4", "Local demo video", "unverified local video provenance"),
    }
    catalog = {}
    for identifier, (relative, label, provenance) in candidates.items():
        path = (root / relative).resolve()
        if path.is_relative_to(root.resolve()) and path.is_file():
            catalog[identifier] = {"path": path, "label": label, "provenance": provenance}
    return catalog


def prepare_offline_runtime(root: Path) -> None:
    """Disable external integrations and bound CPU threads before any Ultralytics model/tracker is loaded."""
    os.environ["YOLO_CONFIG_DIR"] = str(root / "outputs/phase7/ultralytics")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["OMP_NUM_THREADS"] = "4"
    os.environ["MKL_NUM_THREADS"] = "4"
    disable_external_logging()
    import torch

    torch.set_num_threads(4)
    cv2.setNumThreads(4)


def encode_frame(frame: np.ndarray) -> bytes:
    """Bound preview size and encode the latest frame only, avoiding a growing video-frame queue."""
    if frame.shape[1] > 960:
        frame = cv2.resize(frame, (960, round(frame.shape[0] * 960 / frame.shape[1])))
    success, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 78])
    if not success:
        raise RuntimeError("Could not encode dashboard frame.")
    return encoded.tobytes()


class ResearchPipeline:
    """Own one bounded simulation or one local capture/detector/tracker chain, never a mixture."""

    def __init__(self, config: dict, root: Path, catalog: dict, *, detector_factory=create_detector,
                 tracker_factory=create_tracker, stream_factory=VideoStream) -> None:
        """Create a session; injectable boundaries let integration tests avoid model downloads and cameras."""
        self.config = config
        self.stream = None
        self.detector = None
        self.tracker = None
        self.frame_number = 0
        self.last_timestamp_s = -1.0
        self.jpeg = None
        self.monitor = PerformanceMonitor()
        self.generator = np.random.default_rng(config["seed"])
        self.risk_config = RiskConfig(forklift_radius_m=config["forklift_radius_m"],
                                      pedestrian_radius_m=config["pedestrian_radius_m"],
                                      high_ttc_s=config["high_ttc_s"],
                                      caution_clearance_m=config["caution_clearance_m"])
        self.calibration = None
        self.estimators = {}
        try:
            if config["mode"] == "simulation":
                self.camera = VirtualCamera(config["camera_angle"])
                self.controls = self.camera.project_floor(CONTROL_POINTS_M)
                if config["calibration_enabled"]:
                    self.calibration = FloorCalibration.fit(self.controls, CONTROL_POINTS_M,
                        camera_id=self.camera.camera_id, image_size=self.camera.image_size, seed=config["seed"])
                    self.estimators = {label: MotionEstimator(self.calibration) for label in ("forklift", "pedestrian")}
                self.period_s = 0.1
                self.provenance = "SIMULATED observations / exact scenario IDs / no YOLO inference"
                self.metadata = {"resolution": list(self.camera.image_size), "source_fps": 10.0, "frame_count": 61}
            else:
                weights = root / "models/factoryshield_phase2e_best.pt"
                if not weights.is_file():
                    raise FileNotFoundError("Local custom weights missing: models/factoryshield_phase2e_best.pt; no automatic download.")
                if config["source_id"] == "webcam":
                    source, origin = config["camera_index"], "physical camera; capture testing not previously performed"
                else:
                    entry = catalog.get(config["source_id"])
                    if entry is None:
                        raise ValueError("Source is not in the local catalog. Put your video at data/dashboard/demo.mp4.")
                    source, origin = entry["path"], entry["provenance"]
                prepare_offline_runtime(root)
                self.detector = detector_factory(str(weights), config["confidence"], "cpu", config["image_size"])
                self.tracker = tracker_factory(config["tracker"])
                self.stream = stream_factory(source)
                if not self.stream.is_camera and not self.stream.source_fps:
                    raise ValueError("File FPS unavailable; dashboard will not invent capture timestamps.")
                self.period_s = 1 / (self.stream.source_fps or 30)
                self.capture_started = perf_counter()
                self.provenance = f"DETECTED by local custom YOLO / {origin}"
                self.metadata = {"resolution": [self.stream.width, self.stream.height],
                                 "source_fps": self.stream.source_fps, "frame_count": self.stream.frame_count}
            self.engine = CollisionRiskEngine(self.calibration, self.risk_config)
        except Exception:
            self.close()
            raise

    def _simulate(self) -> tuple[np.ndarray, list[dict], tuple[RiskObject, ...], dict]:
        """Project causal noisy floor contacts into Phase 4/5; keep missing scenario identities explicitly unreliable."""
        timestamp = (self.frame_number - 1) / 10
        states = scenario_state(self.config["scenario"], timestamp)
        objects, risk_objects, visual = [], [], []
        for identifier, label, (position, _) in zip(("S-F1", "S-P1"), ("forklift", "pedestrian"), states):
            missing = label == "pedestrian" and pedestrian_missing(self.config["scenario"], timestamp)
            pixel = self.camera.project_floor([position])[0] + self.generator.normal(0, self.config["noise_px"], 2)
            projection_error = None
            estimator = self.estimators.get(label)
            if estimator is not None and not missing:
                try:
                    estimator.add(project_observation(self.calibration, timestamp, pixel,
                        camera_id=self.camera.camera_id, image_size=self.camera.image_size, plane_confirmed=True))
                except CalibrationError as error:
                    projection_error = str(error)
            estimate = estimator.estimate(timestamp) if estimator else None
            reliable = bool(estimate and estimate.reliable and not missing and not projection_error)
            if projection_error:
                estimate = None
            risk_objects.append(RiskObject(identifier, label, estimate,
                self.config["position_uncertainty_m"], self.config["velocity_uncertainty_m_s"]))
            observed = [] if estimator is None else [{"timestamp_s": item.timestamp_s,
                "position_m": [item.position.x_m, item.position.y_m]} for item in estimator.observations]
            predictions = [asdict(item) for item in estimator.predict(estimate)] if reliable else []
            objects.append({"id": identifier, "label": label, "confidence": None,
                "identity_kind": "exact synthetic identity", "observed": not missing,
                "reliable": reliable, "reasons": list(estimate.reasons) if estimate else ["uncalibrated_or_invalid_projection"],
                "position_m": list(estimate.observed_position_m) if estimate and estimate.observed_position_m else None,
                "speed_m_s": estimate.speed_m_s if reliable else None,
                "velocity_m_s": estimate.velocity_m_s if reliable else None,
                "observed_path": observed, "predictions": predictions,
                "age_s": estimate.age_s if estimate else None})
            if not missing:
                visual.append({"id": identifier, "label": "person" if label == "pedestrian" else label,
                               "ground_truth_m": position, "observed_pixel": pixel})
        frame = render_warehouse(self.camera, self.controls, visual)
        return frame, objects, tuple(risk_objects), {"inference_ms": None, "tracking_ms": None,
            "detections": None, "lost_ids": [item["id"] for item in objects if not item["observed"]]}

    def _detect(self) -> tuple[np.ndarray | None, list[dict], tuple[RiskObject, ...], dict]:
        """Reuse capture, detection and class-aware tracking; never transfer virtual calibration to an unrelated video."""
        frame = self.stream.read()
        if frame is None:
            return None, [], (), {}
        timestamp = (perf_counter() - self.capture_started if self.stream.is_camera
                     else (self.stream.frame_number - 1) / self.stream.source_fps)
        timestamp = max(timestamp, self.last_timestamp_s + 1e-6)
        self.last_timestamp_s = timestamp
        detection = self.detector.detect(frame)
        import torch

        torch.set_num_threads(4)
        cv2.setNumThreads(4)
        tracking = self.tracker.update(detection.detections, self.frame_number, timestamp)
        objects = [{"id": f"T-{item.track_id}", "label": item.label, "confidence": item.confidence,
            "identity_kind": self.config["tracker"], "observed": True, "reliable": False,
            "reasons": ["video_has_no_verified_metric_calibration"], "box": list(item.box),
            "position_m": None, "speed_m_s": None, "velocity_m_s": None,
            "observed_path": [], "predictions": [], "age_s": 0.0} for item in tracking.tracks]
        frame = draw_detections(frame, detection.detections)
        frame = draw_tracks(frame, tracking.tracks)
        return frame, objects, tuple(RiskObject(item["id"], item["label"], None) for item in objects), {
            "inference_ms": detection.inference_ms, "tracking_ms": tracking.tracking_ms,
            "detections": len(detection.detections), "lost_ids": list(tracking.lost_ids)}

    def step(self) -> dict | None:
        """Process one frame and return immutable JSON-friendly evidence; EOF is not an empty safe scene."""
        started = perf_counter()
        if self.config["mode"] == "simulation" and self.frame_number >= 61:
            return None
        self.frame_number += 1
        frame, objects, risk_objects, timings = self._simulate() if self.config["mode"] == "simulation" else self._detect()
        if frame is None:
            return None
        timestamp = (self.frame_number - 1) / 10 if self.config["mode"] == "simulation" else self.last_timestamp_s
        risk = self.engine.evaluate_scene(risk_objects, timestamp)
        self.jpeg = encode_frame(frame)
        metrics = asdict(self.monitor.record_frame(started))
        return {"frame_number": self.frame_number, "timestamp_s": timestamp,
                "provenance": self.provenance, "metadata": self.metadata,
                "calibrated": self.calibration is not None, "floor_size_m": list(FLOOR_SIZE_M),
                "objects": objects, "risk": asdict(risk), "metrics": {**metrics, **timings},
                "calibration": self.calibration.describe() if self.calibration else None}

    def close(self) -> None:
        """Release capture on EOF, stop or failure and drop model/tracker references without altering existing modules."""
        if self.stream is not None:
            self.stream.release()
            self.stream = None
        self.detector = None
        self.tracker = None
