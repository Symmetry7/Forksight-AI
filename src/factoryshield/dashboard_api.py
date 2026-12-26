"""Loopback-only FastAPI dashboard boundary; run with python -m factoryshield.dashboard_api."""

import argparse
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from threading import Lock

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from factoryshield.collision_scenarios import SCENARIOS
from factoryshield.dashboard_pipeline import LIMITATIONS
from factoryshield.dashboard_service import DashboardService
from factoryshield.cctv_api import attach_cctv, make_cctv


ROOT = Path(__file__).resolve().parents[2]


class SessionConfig(BaseModel):
    """Bound all user input; arbitrary files, model downloads, remote sources and public controls are not supported."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    mode: Literal["simulation", "video"] = "simulation"
    scenario: Literal[*SCENARIOS] = "crossing"
    source_id: str = Field(default="warehouse_camera_0", max_length=80)
    camera_index: int = Field(default=0, ge=0, le=8)
    tracker: Literal["bytetrack", "botsort"] = "bytetrack"
    confidence: float = Field(default=0.1, ge=0, le=1)
    image_size: Literal[640, 960] = 640
    seed: int = Field(default=42, ge=0, lt=2 ** 31)
    camera_angle: float = Field(default=40, ge=15, le=75)
    noise_px: float = Field(default=0, ge=0, le=3)
    calibration_enabled: bool = True
    position_uncertainty_m: float = Field(default=0.1, ge=0, le=1)
    velocity_uncertainty_m_s: float = Field(default=0.1, ge=0, le=1.5)
    forklift_radius_m: float = Field(default=1, ge=0.1, le=3)
    pedestrian_radius_m: float = Field(default=0.35, ge=0.1, le=1)
    high_ttc_s: float = Field(default=1.5, ge=0.1, le=3)
    caution_clearance_m: float = Field(default=0.5, ge=0, le=2)


class Control(BaseModel):
    """Limit session actions to research playback controls, never physical actuation."""

    model_config = ConfigDict(extra="forbid")
    action: Literal["pause", "resume", "stop"]


def create_app(service: DashboardService | None = None, root: Path = ROOT, cctv=None) -> FastAPI:
    """Compose testable API routes, safe local controls and an optional built React application."""
    if service is None and cctv is None:
        require_checkout(root)
    service = service or DashboardService(root)
    cctv = cctv or make_cctv(root)
    pipeline_gate = Lock()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        """Ensure server shutdown cooperatively releases the one active capture/model session."""
        yield
        service.close()
        cctv.close()

    application = FastAPI(title="ForkSight AI Research Dashboard", lifespan=lifespan)
    application.state.dashboard = service
    attach_cctv(application, cctv, service, pipeline_gate)
    application.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])

    @application.middleware("http")
    async def local_boundary(request: Request, call_next):
        """Reject cross-origin mutations and cache-free all evidence; this is not an authenticated public service."""
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            origin = request.headers.get("origin")
            if origin and origin != f"{request.url.scheme}://{request.headers.get('host')}":
                return JSONResponse({"detail": "Cross-origin session controls are not allowed."}, status_code=403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    @application.get("/api/catalog")
    def catalog() -> dict:
        """List scenario/source choices and honest validation constraints without opening any source."""
        return {"scenarios": list(SCENARIOS), "sources": [
            {"id": identifier, "label": item["label"], "provenance": item["provenance"]}
            for identifier, item in service.catalog.items()], "limitations": list(LIMITATIONS),
            "webcam_note": "Optional physical camera; not tested on this machine", "device": "cpu"}

    @application.get("/api/state")
    def state() -> dict:
        """Poll detached evidence; requests never advance detection, simulation or tracker time."""
        return service.snapshot()

    @application.post("/api/session")
    def start(config: SessionConfig) -> dict:
        """Start a fresh session, validating local source IDs before any model initialization."""
        if config.mode == "video" and config.source_id not in (*service.catalog, "webcam"):
            raise HTTPException(422, "Unknown local source ID; no arbitrary paths or URLs are accepted.")
        try:
            with pipeline_gate:
                if cctv.worker and cctv.worker.is_alive():
                    raise RuntimeError('An uploaded CCTV analysis is running. Cancel it or wait before starting a lab/camera session.')
                return service.start(config.model_dump())
        except RuntimeError as error:
            raise HTTPException(409, str(error)) from error

    @application.post("/api/control")
    def control(command: Control) -> dict:
        """Handle playback state changes and return explicit UNKNOWN while observations are frozen."""
        try:
            return service.control(command.action)
        except (RuntimeError, ValueError) as error:
            raise HTTPException(409, str(error)) from error

    @application.get("/api/events")
    def events() -> list[dict]:
        """Read experimental risk transitions from this session's bounded in-memory ledger."""
        return service.events()

    @application.get("/api/events/export")
    def export() -> JSONResponse:
        """Download local research events only after an explicit browser action; no telemetry or remote upload."""
        return JSONResponse({"experimental": True, "limitations": list(LIMITATIONS), "events": service.events()},
            headers={"Content-Disposition": 'attachment; filename="forksight-ai-research-events.json"'})

    @application.get("/api/frame/{session_id}/{frame_number}.jpg")
    def frame(session_id: str, frame_number: int) -> Response:
        """Return the newest JPEG for the current session, not an archive or a queued stream."""
        content = service.frame(session_id)
        if content is None:
            raise HTTPException(404, "No preview frame in this session.")
        return Response(content, media_type="image/jpeg")

    dist = root / "dashboard/dist"
    if (dist / "index.html").is_file():
        application.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

        @application.get("/")
        def index() -> FileResponse:
            """Serve the built React dashboard from the same origin as its API."""
            return FileResponse(dist / "index.html")
    else:
        @application.get("/")
        def build_needed() -> dict:
            """Explain a missing frontend build instead of pretending the dashboard exists."""
            return {"detail": "Build the UI: cd dashboard; npm install; npm run build. See docs/phase7-dashboard.md."}

    return application


def require_checkout(root: Path) -> None:
    """Fail before opening the archive when source-only runtime assets are unavailable."""
    if not (root / 'configs/model_registry.json').is_file() or not (root / 'dashboard/dist/index.html').is_file():
        raise FileNotFoundError('Run from a source checkout / editable install containing configs/model_registry.json; build dashboard/dist with npm.cmd --prefix dashboard run build.')


def main() -> None:
    """Start one local CPU research server; loopback binding is deliberate, not a production deployment."""
    parser = argparse.ArgumentParser(description="ForkSight AI local research dashboard")
    parser.add_argument("--port", type=int, default=8000)
    arguments = parser.parse_args()
    try:
        require_checkout(ROOT)
    except FileNotFoundError as error:
        parser.error(str(error))
    import uvicorn

    uvicorn.run(create_app(), host="127.0.0.1", port=arguments.port, log_level="info")


if __name__ == "__main__":
    main()
