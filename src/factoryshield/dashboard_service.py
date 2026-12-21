"""Single-owner dashboard worker, bounded event ledger and fail-closed presentation snapshots."""

from collections import deque
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import threading
from time import monotonic
from uuid import uuid4

from factoryshield.dashboard_pipeline import LIMITATIONS, ResearchPipeline, source_catalog


def unknown_snapshot(snapshot: dict, reason: str) -> dict:
    """Hide current forecasts and numeric risk on stale/paused/stopped evidence, retaining labelled historical trails."""
    result = deepcopy(snapshot)
    result["metric_live"] = False
    result["risk"] = {"level": "UNKNOWN", "reasons": [reason], "pairs": []}
    for item in result.get("objects", []):
        item.update(reliable=False, speed_m_s=None, velocity_m_s=None, predictions=[], reasons=[reason])
    return result


def empty_snapshot() -> dict:
    """Return an explicit idle state without fake zero latency, positions or a safe empty scene."""
    return {"session_id": None, "status": "idle", "mode": None, "frame_number": 0,
            "timestamp_s": None, "provenance": "No source running", "calibrated": False,
            "metric_live": False, "metadata": {}, "objects": [], "metrics": {},
            "risk": {"level": "UNKNOWN", "reasons": ["no_observations"], "pairs": []},
            "limitations": list(LIMITATIONS), "config": None, "error": None,
            "frame_url": None, "evidence_age_s": None}


class DashboardService:
    """Run at most one pipeline off the HTTP thread; slow browsers cannot queue or advance inference."""

    def __init__(self, root: Path, *, pipeline_factory=ResearchPipeline, clock=monotonic,
                 stale_after_s: float = 1.5) -> None:
        """Bind workspace sources and injectable runtime/clock while leaving cameras and models unopened."""
        self.root = root.resolve()
        self.catalog = source_catalog(self.root)
        self.pipeline_factory = pipeline_factory
        self.clock = clock
        self.stale_after_s = stale_after_s
        self._lock = threading.RLock()
        self._commands = threading.Lock()
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread = None
        self._paused = False
        self._snapshot = empty_snapshot()
        self._last_update = None
        self._jpeg = None
        self._events = deque(maxlen=250)
        self._last_event = None
        self._event_number = 0

    def _record(self, state: dict) -> None:
        """Log risk/reliability transitions once, with session provenance and bounded local memory only."""
        signature = (state["risk"]["level"], tuple(state["risk"]["reasons"]), state["status"])
        if signature == self._last_event:
            return
        self._last_event = signature
        self._event_number += 1
        self._events.append({"event_id": self._event_number, "session_id": state["session_id"],
            "wall_time_utc": datetime.now(timezone.utc).isoformat(), "timestamp_s": state["timestamp_s"],
            "mode": state["mode"], "provenance": state["provenance"], "status": state["status"],
            "scenario_or_source": (state.get("config") or {}).get("scenario" if state["mode"] == "simulation" else "source_id"),
            "level": state["risk"]["level"], "reasons": state["risk"]["reasons"],
            "pairs": deepcopy(state["risk"]["pairs"]), "experimental": True})

    def _stop_worker(self) -> None:
        """Request cooperative shutdown; reject replacement if a backend is still blocked instead of opening a second capture."""
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            if self._thread.is_alive():
                raise RuntimeError("Previous backend is still stopping. Retry shortly; no second session was opened.")
            self._thread = None

    def start(self, config: dict) -> dict:
        """Replace a finished/stoppable session with fresh IDs, state and events; initialization runs asynchronously."""
        with self._commands:
            self._stop_worker()
            with self._lock:
                self._stop = threading.Event()
                self._wake = threading.Event()
                self._paused = False
                self._last_update = None
                self._jpeg = None
                self._events.clear()
                self._last_event = None
                self._event_number = 0
                self._snapshot = {**empty_snapshot(), "session_id": uuid4().hex[:12], "status": "starting",
                                  "mode": config["mode"], "config": deepcopy(config)}
                self._record(self._snapshot)
                self._thread = threading.Thread(target=self._run, args=(deepcopy(config),), daemon=True,
                                                name="factoryshield-research-session")
                self._thread.start()
            return self.snapshot()

    def _run(self, config: dict) -> None:
        """Own pipeline lifetime and paced publication; always close capture after EOF, failures or stop."""
        pipeline = None
        try:
            pipeline = self.pipeline_factory(config, self.root, self.catalog)
            run_started = self.clock()
            while not self._stop.is_set():
                with self._lock:
                    paused = self._paused
                if paused:
                    self._wake.wait(0.25)
                    self._wake.clear()
                    continue
                iteration_started = self.clock()
                evidence = pipeline.step()
                with self._lock:
                    if self._stop.is_set():
                        break
                    if evidence is None:
                        self._snapshot = unknown_snapshot(self._snapshot, "end_of_source_historical_evidence_only")
                        self._snapshot["status"] = "ended"
                        self._record(self._snapshot)
                        break
                    self._last_update = self.clock()
                    evidence["metrics"]["backend_fps"] = evidence["frame_number"] / max(1e-6, self._last_update - run_started)
                    evidence["metrics"]["active_objects"] = sum(item["observed"] for item in evidence["objects"])
                    self._jpeg = pipeline.jpeg
                    self._snapshot = {**self._snapshot, **evidence, "status": "running", "metric_live": True,
                        "frame_url": f"/api/frame/{self._snapshot['session_id']}/{evidence['frame_number']}.jpg"}
                    if self._paused:
                        self._snapshot = unknown_snapshot(self._snapshot, "paused_historical_evidence_only")
                        self._snapshot["status"] = "paused"
                    self._record(self._snapshot)
                self._stop.wait(max(0, pipeline.period_s - (self.clock() - iteration_started)))
        except Exception as error:
            with self._lock:
                self._snapshot = unknown_snapshot(self._snapshot, "backend_failure")
                self._snapshot.update(status="error", error=f"{type(error).__name__}: {error}")
                self._record(self._snapshot)
        finally:
            if pipeline is not None:
                pipeline.close()

    def control(self, action: str) -> dict:
        """Pause/resume or stop without reusing frames as fresh evidence; stop waits for resource release."""
        with self._commands:
            if action == "stop":
                with self._lock:
                    self._snapshot = unknown_snapshot(self._snapshot, "stopped_historical_evidence_only")
                    self._snapshot["status"] = "stopped"
                    self._record(self._snapshot)
                self._stop_worker()
            elif action in ("pause", "resume"):
                with self._lock:
                    if self._snapshot["status"] not in ("running", "paused", "starting"):
                        raise ValueError("Start a session before pausing or resuming.")
                    self._paused = action == "pause"
                    self._snapshot = unknown_snapshot(self._snapshot,
                        "paused_historical_evidence_only" if self._paused else "awaiting_new_observations")
                    self._snapshot["status"] = "paused" if self._paused else "starting"
                    self._record(self._snapshot)
                    self._wake.set()
            else:
                raise ValueError("Control must be pause, resume or stop.")
        return self.snapshot()

    def snapshot(self) -> dict:
        """Detach shared state and fail closed if capture publication stalls, even when a backend thread is alive."""
        with self._lock:
            state = deepcopy(self._snapshot)
            age = None if self._last_update is None else max(0, self.clock() - self._last_update)
            if state["status"] == "running" and age is not None and age > self.stale_after_s:
                state = unknown_snapshot(state, "stale_backend_observations")
                self._record(state)
            state["evidence_age_s"] = age
            return state

    def frame(self, session_id: str) -> bytes | None:
        """Serve only the current session's latest JPEG; never leak the previous source after a mode switch."""
        with self._lock:
            return self._jpeg if session_id == self._snapshot["session_id"] else None

    def events(self) -> list[dict]:
        """Expose an auditable copy of the last 250 transitions; export is user-initiated, never an upload."""
        self.snapshot()
        with self._lock:
            return deepcopy(list(self._events))

    def close(self) -> None:
        """Stop the owned worker when the API lifespan ends, releasing resources before process exit."""
        self.control("stop")
