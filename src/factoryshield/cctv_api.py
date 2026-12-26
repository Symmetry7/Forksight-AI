"""Same-origin browser upload, processing, replay and export routes for the local CCTV investigation archive."""

import csv
import logging
from io import StringIO
from pathlib import Path
from typing import Literal
import uuid
from threading import Lock

from fastapi import HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, model_validator
from starlette.concurrency import run_in_threadpool

from factoryshield.calibration import CalibrationError
from factoryshield.cctv_analysis import CCTVJobs
from factoryshield.cctv_store import ArchiveValidationError, CCTVStore, safe_filename
from factoryshield.model_registry import catalog
from factoryshield.industrial import GROUND_HAZARDS
from factoryshield.industrial_risk import validate_zone


class HazardZone(BaseModel):
    """Explicit convex ground-plane exclusion footprint, not inferred overhead height."""

    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    id: str = Field(min_length=1, max_length=40, pattern=r'^[A-Za-z0-9_-]+$')
    kind: Literal['restricted_machinery', 'overhead_exclusion', 'crossing', 'obstructed_path']
    points_m: list[tuple[float, float]] = Field(min_length=3, max_length=16)
    plane_confirmed: bool = False

    @model_validator(mode='after')
    def convex_floor_zone(self):
        validate_zone(self.model_dump())
        return self


class AnalysisOptions(BaseModel):
    """Bound inference and uncertainty settings; replay never mutates a completed analysis."""

    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    video_id: str = Field(min_length=1, max_length=40)
    workflow: Literal['progressive', 'process_first'] = 'process_first'
    tracker: Literal['bytetrack', 'botsort'] = 'bytetrack'
    model_id: str = Field(default='v1', min_length=1, max_length=64)
    confidence: float = Field(default=.1, ge=0, le=1)
    image_size: Literal[640, 960] = 640
    track_low_confidence: float = Field(default=.1, ge=0, le=1)
    track_high_confidence: float = Field(default=.25, ge=0, le=1)
    track_new_confidence: float = Field(default=.3, ge=0, le=1)
    position_uncertainty_m: float = Field(default=.2, ge=0, le=1)
    velocity_uncertainty_m_s: float = Field(default=.2, ge=0, le=1.5)
    forklift_radius_m: float = Field(default=1, ge=.1, le=3)
    pedestrian_radius_m: float = Field(default=.35, ge=.1, le=1)
    horizon_s: float = Field(default=3, ge=1.5, le=5)
    asset_radii_m: dict[str, float] = Field(default_factory=dict)
    zones: list[HazardZone] = Field(default_factory=list, max_length=16)

    @model_validator(mode='after')
    def ordered_thresholds(self):
        """Reject incompatible association bands before creating a job or loading weights."""
        if not self.track_low_confidence < self.track_high_confidence <= self.track_new_confidence:
            raise ValueError('Use track low < high <= new-track confidence.')
        if (any(label not in GROUND_HAZARDS or not .1 <= radius <= 10 for label, radius in self.asset_radii_m.items())
                or len({zone.id for zone in self.zones}) != len(self.zones)):
            raise ValueError('Use valid ground-asset radii and unique zone identities.')
        return self


class CalibrationInput(BaseModel):
    """Require actual measured references and explicit floor/contact assumptions; no guessed metric mapping."""

    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    pixel_points: list[tuple[float, float]] = Field(min_length=4, max_length=32)
    floor_points_m: list[tuple[float, float]] = Field(min_length=4, max_length=32)
    plane_confirmed: Literal[True]
    contact_assumption_confirmed: Literal[True]
    measurement_note: str = Field(min_length=5, max_length=600)


def attach_cctv(application, jobs, legacy=None, gate=None):
    """Add testable archive routes without replacing existing Phase 7 capture or simulation endpoints."""
    store = jobs.store
    gate = gate or Lock()
    application.state.cctv = jobs

    def found(operation, *arguments):
        """Translate archive identity misses to controlled HTTP errors, never filesystem exceptions."""
        try:
            return operation(*arguments)
        except KeyError as error:
            raise HTTPException(404, str(error)) from error

    @application.get('/api/cctv/library')
    def library():
        """Return persistent sources, analysis sessions and measured local storage usage."""
        models = catalog(store.root)
        return {'videos': store.videos(), 'sessions': store.sessions(), 'limits': store.limits(), 'models': models,
                'runtime': {'model': 'Custom YOLO11n', 'device': 'cpu',
                    'weights_available': any(model['id'] == 'v1' and model['available'] for model in models)}}

    @application.post('/api/cctv/videos', status_code=201)
    async def upload(request: Request, filename: str):
        """Stream an actual browser File body with strict byte, storage, format and full-decoding validation."""
        try:
            filename = safe_filename(filename)
        except ValueError as error:
            raise HTTPException(415, str(error)) from error
        if not store.upload_lock.acquire(blocking=False):
            raise HTTPException(409, 'Another upload is being validated. Wait before uploading another file.')
        identifier = uuid.uuid4().hex
        staging = store.managed(f'staging/{identifier}.part')
        staging.parent.mkdir(exist_ok=True)
        try:
            declared = request.headers.get('content-length')
            if declared and (not declared.isdecimal() or int(declared) > store.max_upload_bytes):
                raise HTTPException(413, f'The file exceeds the {store.max_upload_bytes:,} byte per-video upload limit.')
            store.check_space()
            received = 0
            with staging.open('xb') as destination:
                async for chunk in request.stream():
                    received += len(chunk)
                    if received > store.max_upload_bytes:
                        raise HTTPException(413, f'The file exceeds the {store.max_upload_bytes:,} byte per-video upload limit.')
                    store.check_space(len(chunk))
                    await run_in_threadpool(destination.write, chunk)
            if received == 0 or declared and received != int(declared):
                raise HTTPException(400, 'Upload was empty or interrupted before all declared bytes arrived.')
            return await run_in_threadpool(store.validate_upload, staging, filename, identifier)
        except HTTPException:
            raise
        except (ArchiveValidationError, CalibrationError) as error:
            raise HTTPException(422, str(error)) from error
        except Exception as error:
            logging.getLogger(__name__).exception('CCTV upload could not be committed')
            raise HTTPException(400, 'Upload could not be committed. Check the server log and retry with a valid video.') from error
        finally:
            staging.unlink(missing_ok=True)
            store.upload_lock.release()

    @application.get('/api/cctv/videos/{identifier}/poster.jpg')
    def poster(identifier: str):
        """Serve a validated video's first decoded frame for source inspection and calibration."""
        found(store.video, identifier)
        return FileResponse(store.managed(f'videos/{identifier}.jpg'), media_type='image/jpeg')

    @application.delete('/api/cctv/videos/{identifier}')
    def delete(identifier: str):
        """Explicitly remove a local source and all its analyses, never shared datasets or benchmark results."""
        try:
            found(jobs.delete_video, identifier)
        except RuntimeError as error:
            raise HTTPException(409, str(error)) from error
        return {'deleted': identifier}

    @application.put('/api/cctv/videos/{identifier}/calibration')
    def calibration(identifier: str, config: CalibrationInput):
        """Validate known pixel/metre correspondences and save a version for future analysis jobs only."""
        try:
            return found(store.set_calibration, identifier, config.model_dump())
        except (ValueError, CalibrationError) as error:
            raise HTTPException(422, str(error)) from error

    @application.delete('/api/cctv/videos/{identifier}/calibration')
    def remove_calibration(identifier: str):
        """Disable future metric estimates without rewriting existing incident evidence."""
        found(store.clear_calibration, identifier)
        return found(store.video, identifier)

    @application.post('/api/cctv/sessions', status_code=202)
    def start(options: AnalysisOptions):
        """Start progressive or process-first background analysis with separate IDs and frozen settings."""
        try:
            with gate:
                if legacy and legacy.snapshot()['status'] in ('running', 'starting', 'paused'):
                    raise RuntimeError('Stop the Simulation lab / camera session before starting uploaded-video analysis.')
                return found(jobs.start, options.video_id, options.model_dump(exclude={'video_id'}))
        except RuntimeError as error:
            raise HTTPException(409, str(error)) from error
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @application.get('/api/cctv/sessions/{identifier}')
    def progress(identifier: str):
        """Read progress without triggering inference, advancing frames or changing stored identities."""
        return found(store.session, identifier)

    @application.post('/api/cctv/sessions/{identifier}/cancel')
    def cancel(identifier: str):
        """Request cooperative cancellation and retain the processed portion as partial evidence."""
        return found(jobs.cancel, identifier)

    @application.get('/api/cctv/sessions/{identifier}/frames/{number:int}')
    def frame_data(identifier: str, number: int):
        """Fetch exact indexed frame analysis for replay; not an approximation to the most recent frame."""
        return found(store.frame, identifier, number)

    @application.get('/api/cctv/sessions/{identifier}/timeline')
    def timeline(identifier: str):
        """Read actual archived capture timestamps for synchronized variable-rate playback."""
        return found(store.timeline, identifier)

    @application.get('/api/cctv/sessions/{identifier}/frames/{number:int}.jpg')
    def frame_image(identifier: str, number: int):
        """Serve the raw image committed with this exact immutable analysis frame."""
        found(store.frame, identifier, number)
        path = store.managed(f'sessions/{identifier}/frames/{number:06d}.jpg')
        if not path.is_file():
            raise HTTPException(404, 'Matching stored frame image is missing. Evidence is incomplete.')
        return FileResponse(path, media_type='image/jpeg')

    @application.get('/api/cctv/incidents')
    def incidents(session_id: str | None = None):
        """List persistent events, optionally scoped to one analysis rather than flooding consecutive-frame alerts."""
        if session_id:
            found(store.session, session_id)
        return store.incidents(session_id)

    @application.get('/api/cctv/incidents/{identifier}/evidence.jpg')
    def evidence(identifier: str):
        """Read the stored matching screenshot; opening history never reruns detection."""
        event = next((item for item in store.incidents() if item['id'] == identifier), None)
        if event is None:
            raise HTTPException(404, 'Incident not found')
        path = store.managed(f"sessions/{event['session_id']}/evidence/{identifier}.jpg")
        if not path.is_file():
            raise HTTPException(404, 'Stored incident screenshot is missing. Evidence is incomplete.')
        return FileResponse(path,
                            media_type='image/jpeg', filename=f"forksight-ai-{event['frame_number']}-{identifier[:8]}.jpg")

    @application.get('/api/cctv/sessions/{identifier}/export/{format}')
    def export(identifier: str, format: Literal['json', 'csv']):
        """Export auditable source/session/calibration data or spreadsheet-safe incident rows."""
        session = found(store.session, identifier)
        events = store.incidents(identifier)
        headers = {'Content-Disposition': f'attachment; filename="forksight-ai-{identifier[:8]}.{format}"'}
        if format == 'json':
            return JSONResponse({'session': session, 'incidents': events,
                'disclosure': 'Experimental recorded assessments; not industrial safety validation. See frozen source timestamp_basis and calibration provenance.'}, headers=headers)
        output = StringIO()
        writer = csv.writer(output)
        writer.writerow(['session_id', 'source', 'frame', 'timestamp_s', 'worker_id', 'forklift_id', 'classification', 'risk',
                         'separation_m', 'ttc_s', 'reliability', 'detector_confidence_not_event_probability'])
        for event in reversed(events):
            row = [identifier, event['filename'], event['frame_number'], event['timestamp_s'], event['worker_id'],
                   event['forklift_id'], event['classification'], event['risk_level'],
                   event['assessment'].get('current_center_distance_m'), event['assessment'].get('ttc_s'),
                   event['reliability'], event['minimum_detection_confidence']]
            writer.writerow(["'" + value if isinstance(value, str) and value.startswith(('=', '+', '-', '@', '\t', '\r')) else value for value in row])
        return Response(output.getvalue(), media_type='text/csv', headers=headers)


def make_cctv(root):
    """Construct the default persistent local archive and existing custom-model CPU worker."""
    return CCTVJobs(CCTVStore(Path(root)))
