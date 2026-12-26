"""Bounded local video ingestion and persistent SQLite evidence; no arbitrary filesystem paths are exposed."""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import logging
import math
from pathlib import Path
import shutil
import sqlite3
from statistics import median
import threading
from time import monotonic
import uuid

import cv2

from factoryshield.calibration import FloorCalibration


EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".mpeg", ".mpg"}
MAX_UPLOAD_BYTES = 256 * 1024 ** 2
MAX_STORAGE_BYTES = 1024 ** 3
MIN_FREE_BYTES = 2 * 1024 ** 3
MAX_DURATION_S = 600
MAX_FRAMES = 18000


class ArchiveValidationError(ValueError):
    """An expected, path-free archive validation message safe to show to the investigator."""


def remove_uncommitted_image(path):
    """Best-effort rollback without replacing the original database failure."""
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logging.getLogger(__name__).exception('Could not remove uncommitted archive image')


def utc_now():
    """Store timezone-aware UTC audit times independently from video capture timestamps."""
    return datetime.now(timezone.utc).isoformat()


def serialize(value):
    """Reject NaN/Infinity before evidence is persisted or returned as JSON."""
    return json.dumps(value, separators=(',', ':'), allow_nan=False)


def safe_filename(filename):
    """Keep only a display basename; source paths are always independently generated UUIDs."""
    name = filename.replace('\\', '/').split('/')[-1].strip()
    if not name or len(name) > 180 or any(ord(character) < 32 for character in name):
        raise ArchiveValidationError("Choose a filename of 1–180 printable characters.")
    if Path(name).suffix.casefold() not in EXTENSIONS:
        raise ArchiveValidationError("Unsupported extension. Choose MP4, AVI, MOV, MKV, WebM, M4V or MPEG that OpenCV can decode.")
    return name


def preview_jpeg(frame):
    """Encode a bounded raw preview while keeping all stored coordinates in original-image pixels."""
    height, width = frame.shape[:2]
    if width > 1280:
        frame = cv2.resize(frame, (1280, round(height * 1280 / width)))
    success, encoded = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 84])
    if not success:
        raise ArchiveValidationError("Could not encode a video frame.")
    return encoded.tobytes()


class CCTVStore:
    """Own a private local archive; video and session IDs, never caller paths, identify every operation."""

    def __init__(self, root, *, max_upload_bytes=MAX_UPLOAD_BYTES, max_storage_bytes=MAX_STORAGE_BYTES,
                 min_free_bytes=MIN_FREE_BYTES, directory=None):
        """Initialize transactional storage and make interrupted jobs explicit after application restart."""
        self.root = Path(root).resolve()
        self.directory = Path(directory).resolve() if directory is not None else self.root / 'outputs/cctv'
        self.directory.mkdir(parents=True, exist_ok=True)
        self.database = self.directory / 'archive.sqlite3'
        self.max_upload_bytes = max_upload_bytes
        self.max_storage_bytes = max_storage_bytes
        self.min_free_bytes = min_free_bytes
        self.upload_lock = threading.Lock()
        self._budget_lock = threading.Lock()
        self._reserved_bytes = 0
        self._budget_checked_at = 0.0
        staging = self.directory / 'staging'
        if staging.is_dir():
            for abandoned in staging.glob('*.part'):
                self.managed(abandoned.relative_to(self.directory)).unlink(missing_ok=True)
        with self.connect() as connection:
            connection.executescript('''
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS videos(id TEXT PRIMARY KEY, name TEXT, metadata TEXT, calibration TEXT, created TEXT);
                CREATE TABLE IF NOT EXISTS sessions(id TEXT PRIMARY KEY, video_id TEXT, state TEXT, created TEXT);
                CREATE TABLE IF NOT EXISTS frames(session_id TEXT, number INTEGER, payload TEXT,
                    PRIMARY KEY(session_id,number));
                CREATE TABLE IF NOT EXISTS incidents(id TEXT PRIMARY KEY, session_id TEXT, frame INTEGER, payload TEXT);
                CREATE INDEX IF NOT EXISTS incidents_session ON incidents(session_id,frame);
            ''')
            for row in connection.execute('SELECT id,state FROM sessions').fetchall():
                state = json.loads(row['state'])
                if state['status'] in ('queued', 'processing', 'cancelling'):
                    state.update(status='interrupted', error='Application stopped before analysis completed. Retained frames are partial historical evidence.')
                    connection.execute('UPDATE sessions SET state=? WHERE id=?', (serialize(state), row['id']))

    @contextmanager
    def connect(self):
        """Create and close a short-lived SQLite connection for thread-safe transactional reads/writes."""
        connection = sqlite3.connect(self.database, timeout=15)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def managed(self, relative):
        """Resolve only application-owned paths and reject traversal, including symlink escapes."""
        path = (self.directory / relative).resolve()
        if self.directory not in path.parents:
            raise ArchiveValidationError("Path is outside the managed archive.")
        return path

    def used_bytes(self):
        """Measure all private uploads, previews and evidence rather than only original input sizes."""
        total = 0
        for path in self.directory.rglob('*'):
            try:
                if path.is_file():
                    total += path.stat().st_size
            except FileNotFoundError:
                continue
        return total

    def check_space(self, incoming=0):
        """Reserve bounded write credit under a lock; reconcile disk usage at least every five seconds.

        Positive reservations are consumed before writing, including conservative SQLite
        overhead supplied by callers. Failed writes do not refund credit. A zero-byte
        check forces reconciliation at job/upload boundaries. Only this store may write
        into its managed archive; external edits require a fresh zero-byte check.
        """
        if type(incoming) is not int or incoming < 0:
            raise ArchiveValidationError('Incoming storage reservation must be nonnegative integer bytes.')
        with self._budget_lock:
            now = monotonic()
            if incoming == 0 or incoming > self._reserved_bytes or now - self._budget_checked_at >= 5:
                available = self.max_storage_bytes - self.used_bytes()
                self._reserved_bytes = min(16 * 1024 ** 2, available)
                self._budget_checked_at = now
                if incoming > self._reserved_bytes and incoming <= available:
                    self._reserved_bytes = incoming
            if incoming > self._reserved_bytes:
                raise ArchiveValidationError(f"ForkSight AI storage limit of {self.max_storage_bytes:,} bytes reached. Delete an old video and its analyses in the library.")
            if shutil.disk_usage(self.directory).free - incoming < self.min_free_bytes:
                raise ArchiveValidationError(f"Insufficient disk space. Keep at least {self.min_free_bytes:,} bytes free outside the ForkSight AI archive.")
            self._reserved_bytes -= incoming

    def limits(self):
        """Expose real local upload/storage limits and current usage for actionable frontend errors."""
        return {'max_upload_bytes': self.max_upload_bytes, 'max_storage_bytes': self.max_storage_bytes,
                'used_bytes': self.used_bytes(), 'free_bytes': shutil.disk_usage(self.directory).free,
                'min_free_bytes': self.min_free_bytes, 'max_duration_s': MAX_DURATION_S, 'max_frames': MAX_FRAMES, 'extensions': sorted(EXTENSIONS)}

    def validate_upload(self, staged, name, identifier):
        """Decode the entire bounded upload, reject truncated/variable-size video, then commit its metadata and poster."""
        staged = Path(staged)
        capture = cv2.VideoCapture(str(staged))
        try:
            if not capture.isOpened():
                raise ArchiveValidationError("OpenCV could not open this video. It may be corrupted or use an unsupported codec.")
            fps = float(capture.get(cv2.CAP_PROP_FPS))
            reported_count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            if not math.isfinite(fps) or not .1 <= fps <= 120:
                raise ArchiveValidationError("A finite frame rate from 0.1–120 FPS is required for timestamped analysis.")
            count, first, resolution, timestamps = 0, None, None, []
            while True:
                success, frame = capture.read()
                if not success:
                    break
                if frame is None or frame.ndim != 3 or not frame.size:
                    raise ArchiveValidationError("Video contains an invalid decoded frame.")
                current = (frame.shape[1], frame.shape[0])
                if current[0] * current[1] > 3840 * 2160:
                    raise ArchiveValidationError("Video exceeds the 3840×2160 pixel budget.")
                if resolution and current != resolution:
                    raise ArchiveValidationError("Changing frame dimensions are unsupported; export a constant-resolution video.")
                resolution = current
                timestamps.append(float(capture.get(cv2.CAP_PROP_POS_MSEC)) / 1000)
                if first is None:
                    first = frame.copy()
                count += 1
                if count > MAX_FRAMES or count / fps > MAX_DURATION_S:
                    raise ArchiveValidationError("Clip limit: 10 minutes or 18,000 frames, whichever comes first.")
            if count < 2:
                raise ArchiveValidationError("The file must contain at least two successfully decoded video frames.")
            if math.isfinite(reported_count) and reported_count > 0 and abs(count - reported_count) > 1:
                raise ArchiveValidationError(f"Video appears incomplete: decoded {count} of {round(reported_count)} declared frames.")
            capture.release()
            self.check_space(len(preview_jpeg(first)))
            size = staged.stat().st_size
            path = self.managed(f'videos/{identifier}{Path(name).suffix.casefold()}')
            path.parent.mkdir(exist_ok=True)
            poster = self.managed(f'videos/{identifier}.jpg')
            timestamp_path = self.managed(f'videos/{identifier}.timestamps.json')
            timing_reliable = (all(math.isfinite(value) and value >= 0 for value in timestamps)
                               and all(later > earlier for earlier, later in zip(timestamps, timestamps[1:])))
            if timing_reliable:
                first_timestamp = timestamps[0]
                timestamps = [value - first_timestamp for value in timestamps]
            else:
                timestamps = [index / fps for index in range(count)]
            intervals = [later - earlier for earlier, later in zip(timestamps, timestamps[1:])]
            duration = timestamps[-1] + median(intervals)
            if duration > MAX_DURATION_S:
                raise ArchiveValidationError('Decoded presentation timestamps exceed the 10-minute duration limit.')
            timestamp_path.write_text(serialize(timestamps), encoding='utf8')
            poster.write_bytes(preview_jpeg(first))
            staged.replace(path)
            metadata = {'resolution': list(resolution), 'fps': fps, 'frame_count': count,
                        'duration_s': duration, 'size_bytes': size, 'extension': path.suffix,
                        'timing_reliable': timing_reliable,
                        'constant_frame_rate': max(intervals) - min(intervals) < .001,
                        'timestamp_basis': 'monotonic decoder-reported presentation timestamps, normalized to first frame' if timing_reliable else 'frame index / container FPS fallback; timing unverified, motion/risk withheld',
                        'source_kind': 'recorded_video', 'provenance': 'User-uploaded footage; origin and authenticity unverified'}
            try:
                with self.connect() as connection:
                    connection.execute('INSERT INTO videos VALUES(?,?,?,?,?)', (identifier, name, serialize(metadata), None, utc_now()))
            except Exception:
                path.unlink(missing_ok=True)
                poster.unlink(missing_ok=True)
                timestamp_path.unlink(missing_ok=True)
                raise
            return self.video(identifier)
        finally:
            capture.release()

    def videos(self):
        """List persistent source metadata without opening cameras or inference models."""
        with self.connect() as connection:
            identifiers = [row['id'] for row in connection.execute('SELECT id FROM videos ORDER BY created DESC')]
        return [self.video(identifier) for identifier in identifiers]

    def video(self, identifier):
        """Look up a source by opaque ID, returning no local filesystem path."""
        with self.connect() as connection:
            row = connection.execute('SELECT * FROM videos WHERE id=?', (identifier,)).fetchone()
        if row is None:
            raise KeyError('Video not found')
        return {'id': row['id'], 'name': row['name'], 'metadata': json.loads(row['metadata']),
                'calibration': json.loads(row['calibration']) if row['calibration'] else None,
                'created_utc': row['created'], 'poster_url': f'/api/cctv/videos/{identifier}/poster.jpg'}

    def source_path(self, identifier):
        """Resolve a registered input only after validating its database identity."""
        video = self.video(identifier)
        return self.managed(f"videos/{identifier}{video['metadata']['extension']}")

    def timestamps(self, identifier):
        """Read the frame-aligned timestamp audit from full upload validation, not a new capture clock."""
        video = self.video(identifier)
        path = self.managed(f'videos/{identifier}.timestamps.json')
        if not path.is_file():
            return [index / video['metadata']['fps'] for index in range(video['metadata']['frame_count'])]
        return json.loads(path.read_text(encoding='utf8'))

    def set_calibration(self, identifier, record):
        """Fit user-measured reference points with explicit unverified provenance and immutable version identity."""
        video = self.video(identifier)
        calibration = FloorCalibration.fit(record['pixel_points'], record['floor_points_m'],
            image_size=tuple(video['metadata']['resolution']), camera_id=identifier, provenance='user_measured_unverified')
        stored = {**record, 'version': uuid.uuid4().hex, 'created_utc': utc_now(),
                  'description': calibration.describe(), 'warning': 'User-measured planar calibration; not independently verified. Four-point fit residual is not an accuracy validation.'}
        with self.connect() as connection:
            connection.execute('UPDATE videos SET calibration=? WHERE id=?', (serialize(stored), identifier))
        return self.video(identifier)

    def clear_calibration(self, identifier):
        """Remove calibration for future jobs without changing any archived session or measurement."""
        self.video(identifier)
        with self.connect() as connection:
            connection.execute('UPDATE videos SET calibration=NULL WHERE id=?', (identifier,))

    def create_session(self, video_id, options):
        """Freeze the source calibration and settings so subsequent edits cannot rewrite previous evidence."""
        video = self.video(video_id)
        identifier = uuid.uuid4().hex
        state = {'id': identifier, 'video_id': video_id, 'filename': video['name'], 'status': 'queued',
                 'options': options, 'calibration': video['calibration'], 'metadata': video['metadata'],
                 'created_utc': utc_now(), 'processed_frames': 0, 'total_frames': video['metadata']['frame_count'],
                 'progress': 0, 'throughput_fps': None, 'inference_ms': None, 'eta_s': None, 'error': None,
                 'valid_tracking_observations': 0, 'reliable_motion_observations': 0, 'risk_frames': {},
                 'partial': True, 'identity_scope': 'session-local detector/tracker IDs; not cross-session identities'}
        state['configuration_warnings'] = (
            ['Detector confidence exceeds tracker low threshold; low-score association candidates are discarded.']
            if options.get('confidence', .1) > options.get('track_low_confidence', .1) else [])
        with self.connect() as connection:
            connection.execute('INSERT INTO sessions VALUES(?,?,?,?)', (identifier, video_id, serialize(state), state['created_utc']))
        self.managed(f'sessions/{identifier}/frames').mkdir(parents=True)
        self.managed(f'sessions/{identifier}/evidence').mkdir()
        return state

    def save_session(self, state):
        """Persist detached progress after completed frame transactions and lifecycle transitions."""
        with self.connect() as connection:
            connection.execute('UPDATE sessions SET state=? WHERE id=?', (serialize(state), state['id']))

    def session(self, identifier):
        """Return one archived session, including explicit interrupted/error/partial status."""
        with self.connect() as connection:
            row = connection.execute('SELECT state FROM sessions WHERE id=?', (identifier,)).fetchone()
        if row is None:
            raise KeyError('Analysis session not found')
        return json.loads(row['state'])

    def sessions(self):
        """List every retained analysis in newest-first order, including prior application launches."""
        with self.connect() as connection:
            return [json.loads(row['state']) for row in connection.execute('SELECT state FROM sessions ORDER BY created DESC')]

    def save_frame(self, identifier, number, frame, payload):
        """Publish matching raw JPEG and analysis atomically; an uncommitted frame cannot be replayed."""
        path = self.managed(f'sessions/{identifier}/frames/{number:06d}.jpg')
        if path.exists():
            raise FileExistsError('Frame evidence is immutable.')
        temporary = path.with_suffix('.part')
        encoded = preview_jpeg(frame)
        encoded_payload = serialize(payload)
        self.check_space(len(encoded) + len(encoded_payload.encode('utf8')) + 8192)
        temporary.write_bytes(encoded)
        temporary.replace(path)
        try:
            with self.connect() as connection:
                connection.execute('INSERT INTO frames VALUES(?,?,?)', (identifier, number, encoded_payload))
        except Exception:
            remove_uncommitted_image(path)
            raise

    def frame(self, identifier, number):
        """Read immutable stored evidence, never run inference while playing or seeking."""
        with self.connect() as connection:
            row = connection.execute('SELECT payload FROM frames WHERE session_id=? AND number=?', (identifier, number)).fetchone()
        if row is None:
            raise KeyError('This frame has not been processed')
        return json.loads(row['payload'])

    def incidents(self, identifier=None):
        """Read persistent event history with the analysis-session identity retained on each record."""
        with self.connect() as connection:
            query = 'SELECT payload FROM incidents' + (' WHERE session_id=?' if identifier else '') + ' ORDER BY rowid DESC'
            return [json.loads(row['payload']) for row in connection.execute(query, (identifier,) if identifier else ())]

    def timeline(self, identifier):
        """Return only committed capture timestamps for time-aware replay, including variable-rate sources."""
        self.session(identifier)
        with self.connect() as connection:
            return [row['timestamp'] for row in connection.execute(
                "SELECT json_extract(payload,'$.timestamp_s') AS timestamp FROM frames WHERE session_id=? ORDER BY number", (identifier,))]

    def save_incident(self, event, screenshot):
        """Persist the exact source-frame screenshot and event measurement payload together."""
        path = self.managed(f"sessions/{event['session_id']}/evidence/{event['id']}.jpg")
        if path.exists():
            raise FileExistsError('Incident evidence is immutable.')
        encoded = preview_jpeg(screenshot)
        self.check_space(len(encoded) + len(serialize(event).encode('utf8')) + 8192)
        path.write_bytes(encoded)
        try:
            with self.connect() as connection:
                connection.execute('INSERT INTO incidents VALUES(?,?,?,?)', (event['id'], event['session_id'], event['frame_number'], serialize(event)))
        except Exception:
            remove_uncommitted_image(path)
            raise

    def delete_video(self, identifier):
        """Delete only verified application-owned source/session paths after the caller has stopped its worker."""
        path = self.source_path(identifier)
        with self.connect() as connection:
            sessions = [row['id'] for row in connection.execute('SELECT id FROM sessions WHERE video_id=?', (identifier,))]
            for session_id in sessions:
                connection.execute('DELETE FROM incidents WHERE session_id=?', (session_id,))
                connection.execute('DELETE FROM frames WHERE session_id=?', (session_id,))
            connection.execute('DELETE FROM sessions WHERE video_id=?', (identifier,))
            connection.execute('DELETE FROM videos WHERE id=?', (identifier,))
        for session_id in sessions:
            directory = self.managed(f'sessions/{session_id}')
            if directory.is_dir():
                shutil.rmtree(directory)
        path.unlink(missing_ok=True)
        self.managed(f'videos/{identifier}.jpg').unlink(missing_ok=True)
        self.managed(f'videos/{identifier}.timestamps.json').unlink(missing_ok=True)
