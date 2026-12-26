import React, { useEffect, useRef, useState } from 'react';
import { Icon, RiskLabel } from '../components/Shared';
import {
  bytes,
  clock,
  contactTime,
  evidenceReason,
  imagePoint,
  isReferencePoint,
  number,
  referenceCoordinate,
} from './format';
import { request } from './useCCTV';
import { IndustrialPanel } from './IndustrialPanel';

/** Show only observed identities and frame-aligned pair geometry; absent coverage remains explicitly unknown. */
export function Inspector({ frame, video, events, onIncident, unavailable }) {
  const [selection, setSelection] = useState('');
  const pairs = frame?.risk.pairs || [];
  const pair = selection
    ? pairs.find(
        (item) => `${item.forklift_id}/${item.pedestrian_id}` === selection,
      )
    : pairs[0];
  useEffect(() => {
    if (!selection && pairs.length)
      setSelection(`${pairs[0].forklift_id}/${pairs[0].pedestrian_id}`);
  }, [selection, pairs]);
  const observed = frame?.objects.filter((item) => item.observed) || [];
  const workers = observed.filter((item) => item.label === 'pedestrian').length;
  const forklifts = observed.filter((item) => item.label === 'forklift').length;
  return (
    <aside className="conflict-inspector" aria-label="Frame investigation">
      <div className="object-counts">
        <div>
          <span>Workers</span>
          <strong>{frame ? workers : '—'}</strong>
        </div>
        <div>
          <span>Forklifts</span>
          <strong>{frame ? forklifts : '—'}</strong>
        </div>
        <RiskLabel level={unavailable ? 'UNKNOWN' : frame?.risk.level} />
      </div>
      <section className="inspector-section">
        <div className="section-title">
          <h2>Tracked objects</h2>
          <span>{frame ? `Frame ${frame.frame_number}` : 'No frame'}</span>
        </div>
        <div
          className="compact-object-list"
          tabIndex="0"
          role="region"
          aria-label="Tracked object observations"
        >
          {frame?.objects.length ? (
            frame.objects.map((object) => (
              <div key={object.id}>
                <span className={`track-swatch ${object.label}`} />
                <strong>{object.id}</strong>
                <span>
                  {object.observed ? number(object.confidence, 2) : 'Missed'}
                </span>
                <span>{number(object.speed_m_s, 2, ' m/s')}</span>
              </div>
            ))
          ) : (
            <p className="inspector-empty">
              {frame
                ? 'No confirmed tracks. Empty detections do not establish a clear scene.'
                : 'Analyze a video to inspect detector and tracker observations.'}
            </p>
          )}
        </div>
        <div className="coverage-slot">
          {frame && !forklifts && (
            <p className="coverage-note">
              No forklift tracked in this frame. Forklift–worker conflict
              detection is unavailable.
            </p>
          )}
        </div>
      </section>
      <IndustrialPanel frame={unavailable ? null : frame} video={video} />
      <section className="inspector-section collision-analysis">
        <div className="section-title">
          <h2>Collision analysis</h2>
          <RiskLabel level={pair?.level} />
        </div>
        <label className="pair-selector">
          <span>Object pair</span>
          <select
            aria-label="Selected object pair"
            value={
              selection ||
              (pair ? `${pair.forklift_id}/${pair.pedestrian_id}` : '')
            }
            disabled={!pairs.length}
            onChange={(event) => setSelection(event.target.value)}
          >
            {!pair && (
              <option value={selection || ''}>
                {selection ? `${selection} · unavailable` : 'No pair available'}
              </option>
            )}
            {pairs.map((item) => (
              <option
                key={`${item.forklift_id}/${item.pedestrian_id}`}
                value={`${item.forklift_id}/${item.pedestrian_id}`}
              >
                {item.forklift_id} / {item.pedestrian_id}
              </option>
            ))}
          </select>
        </label>
        <dl className="pair-measurements">
          <div>
            <dt>Separation</dt>
            <dd>{number(pair?.current_center_distance_m, 2, ' m')}</dd>
          </div>
          <div>
            <dt>Relative velocity</dt>
            <dd>
              {pair?.relative_velocity_m_s
                ? pair.relative_velocity_m_s
                    .map((value) => number(value, 2))
                    .join(', ') + ' m/s'
                : '—'}
            </dd>
          </div>
          <div>
            <dt>Closest approach</dt>
            <dd>{number(pair?.tca_s, 2, ' s')}</dd>
          </div>
          <div>
            <dt>Minimum separation</dt>
            <dd>{number(pair?.minimum_center_distance_m, 2, ' m')}</dd>
          </div>
          <div>
            <dt>Footprint contact</dt>
            <dd>{contactTime(pair)}</dd>
          </div>
          <div>
            <dt>Uncertainty contact</dt>
            <dd>
              {pair?.level === 'UNKNOWN' || !pair
                ? 'Unavailable'
                : pair.uncertainty_ttc_s == null
                  ? `No contact ≤${pair.horizon_s ?? 3} s`
                  : number(pair.uncertainty_ttc_s, 2, ' s')}
            </dd>
          </div>
        </dl>
        <p
          className="evidence-quality"
          title={(pair?.reasons || frame?.risk.reasons || []).join(', ')}
        >
          <Icon name="info" />
          {unavailable
            ? 'Matching frame evidence is unavailable. Assessment withheld.'
            : selection && !pair
              ? 'Selected pair is unavailable in this frame. Assessment withheld.'
              : pair?.level && pair.level !== 'UNKNOWN'
                ? 'Conditional estimate · user calibration and footprint assumptions remain unverified.'
                : frame
                  ? (pair?.reasons?.length ? pair.reasons : frame.risk.reasons)
                      .map(evidenceReason)
                      .join(' ')
                  : video?.calibration
                    ? 'UNKNOWN · no analysis evidence'
                    : 'Floor calibration required for metre-based estimates.'}
        </p>
      </section>
      <section className="inspector-section incident-rail">
        <div className="section-title">
          <h2>Incident history</h2>
          <span>{events.length} transitions</span>
        </div>
        {events.length ? (
          <div className="rail-events">
            {[...events]
              .reverse()
              .slice(-10)
              .reverse()
              .map((event) => (
                <button key={event.id} onClick={() => onIncident(event)}>
                  <time>{clock(event.timestamp_s)}</time>
                  <span>
                    {event.classification}
                    <small>
                      {[event.forklift_id, event.worker_id]
                        .filter(Boolean)
                        .join(' / ') || 'Scene coverage'}
                    </small>
                  </span>
                  <RiskLabel level={event.risk_level} />
                </button>
              ))}
          </div>
        ) : (
          <p className="inspector-empty">
            Recorded assessment transitions will appear here. Click an event to
            inspect its exact frame.
          </p>
        )}
      </section>
    </aside>
  );
}

/** Provide four measured reference corners and explicit physical assumptions before creating any real-video homography. */
export function CalibrationEditor({ video, mutate, onError }) {
  const [points, setPoints] = useState([]);
  const [width, setWidth] = useState('');
  const [depth, setDepth] = useState('');
  const [note, setNote] = useState('');
  const [plane, setPlane] = useState(false);
  const [contact, setContact] = useState(false);
  const [saving, setSaving] = useState(false);
  const image = useRef(null);
  const stage = useRef(null);
  useEffect(() => {
    setPoints([]);
    setPlane(false);
    setContact(false);
    setNote('');
  }, [video?.id]);
  if (!video)
    return (
      <div className="workspace-empty">
        <Icon name="calibration" />
        <h2>Select a video first</h2>
        <p>Calibration belongs to one fixed camera and image resolution.</p>
      </div>
    );
  const resolution = video.metadata.resolution;
  const names = ['Far left', 'Far right', 'Near right', 'Near left'];
  const complete = points
    .map((point, index) => ({ point, index }))
    .filter(({ point }) => isReferencePoint(point));
  const ready = complete.length === 4;
  /** Save only acknowledged measured references; a successful fit is not an accuracy certification. */
  async function save(event) {
    event.preventDefault();
    if (!ready) {
      onError(
        'Enter or select all four floor-reference corners in the stated order.',
      );
      return;
    }
    setSaving(true);
    await mutate(
      `/api/cctv/videos/${video.id}/calibration`,
      {
        pixel_points: points,
        floor_points_m: [
          [0, Number(depth)],
          [Number(width), Number(depth)],
          [Number(width), 0],
          [0, 0],
        ],
        plane_confirmed: plane,
        contact_assumption_confirmed: contact,
        measurement_note: note,
      },
      'PUT',
    );
    setSaving(false);
  }
  return (
    <div className="calibration-workspace">
      <section className="reference-view">
        <div className="section-title">
          <h2>Floor reference points</h2>
          <span>{complete.length} / 4 corners</span>
        </div>
        <div
          className="calibration-image"
          ref={stage}
          onClick={(event) => {
            if (ready) return;
            const point = imagePoint(
              event.clientX,
              event.clientY,
              stage.current.getBoundingClientRect(),
              resolution,
            );
            if (point) {
              const updated = [...points];
              const missing = points.findIndex(
                (item) => !isReferencePoint(item),
              );
              updated[missing < 0 ? points.length : missing] = point.map(
                (value) => Math.round(value * 100) / 100,
              );
              setPoints(updated);
            }
          }}
        >
          <img
            ref={image}
            src={video.poster_url}
            alt="First decoded video frame. Select corners here or enter measured pixel coordinates below."
          />
          <svg
            viewBox={`0 0 ${resolution[0]} ${resolution[1]}`}
            aria-hidden="true"
          >
            {complete.map(({ point, index }) => (
              <g key={index}>
                <circle cx={point[0]} cy={point[1]} r={resolution[0] / 100} />
                <text
                  x={point[0] + resolution[0] / 70}
                  y={point[1]}
                  fontSize={resolution[0] / 55}
                >
                  {index + 1}
                </text>
              </g>
            ))}
            {complete.length > 1 && (
              <polyline
                points={complete.map(({ point }) => point.join(',')).join(' ')}
              />
            )}
          </svg>
        </div>
        <div className="reference-instructions">
          <p>
            Click the measured floor corners or enter their pixel coordinates
            below: far left → far right → near right → near left. Use surveyed
            distances, not guessed dimensions.
          </p>
          <button onClick={() => setPoints([])} disabled={!points.length}>
            Clear points
          </button>
        </div>
        <div className="local-table">
          <table>
            <thead>
              <tr>
                <th>Reference</th>
                <th>Pixel x</th>
                <th>Pixel y</th>
              </tr>
            </thead>
            <tbody>
              {names.map((name, index) => (
                <tr key={name}>
                  <td>
                    {index + 1}. {name}
                  </td>
                  {[0, 1].map((axis) => (
                    <td key={axis}>
                      <input
                        aria-label={`${name} pixel ${axis === 0 ? 'x' : 'y'}`}
                        type="number"
                        step="0.01"
                        min="0"
                        max={resolution[axis] - 1}
                        value={points[index]?.[axis] ?? ''}
                        onChange={(event) =>
                          setPoints(
                            referenceCoordinate(
                              points,
                              index,
                              axis,
                              event.target.value,
                            ),
                          )
                        }
                      />
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
      <form className="reference-form" onSubmit={save}>
        <h2>Measured floor geometry</h2>
        <p>
          Only points inside the reference polygon can produce metric estimates.
          Lens distortion, camera movement, occlusion and inaccurate box
          contacts can invalidate them.
        </p>
        <label>
          Rectangle width (m)
          <input
            type="number"
            min="0.1"
            max="200"
            step="0.01"
            required
            value={width}
            onChange={(event) => setWidth(event.target.value)}
          />
        </label>
        <label>
          Rectangle depth (m)
          <input
            type="number"
            min="0.1"
            max="200"
            step="0.01"
            required
            value={depth}
            onChange={(event) => setDepth(event.target.value)}
          />
        </label>
        <label>
          Measurement source / notes
          <textarea
            required
            minLength="5"
            maxLength="600"
            value={note}
            onChange={(event) => setNote(event.target.value)}
            placeholder="How were these floor distances measured?"
          />
        </label>
        <label className="checkline">
          <input
            type="checkbox"
            checked={plane}
            required
            onChange={(event) => setPlane(event.target.checked)}
          />
          I confirm a fixed camera, planar floor and measured reference corners.
        </label>
        <label className="checkline">
          <input
            type="checkbox"
            checked={contact}
            required
            onChange={(event) => setContact(event.target.checked)}
          />
          I accept that visible box bottom-centres are only assumed ground
          contacts; hidden contacts are unreliable.
        </label>
        <button
          className="cctv-primary"
          type="submit"
          disabled={saving || !ready}
        >
          {saving ? 'Validating…' : 'Save measured references'}
        </button>
        {video.calibration && (
          <div className="calibration-record">
            <strong>User measured · unverified</strong>
            <p>
              Inliers {video.calibration.description.fit.inliers} /{' '}
              {video.calibration.description.fit.control_points}. Fit RMS{' '}
              {number(
                video.calibration.description.fit.inlier_rms_px,
                3,
                ' px',
              )}
              ; all-reference RMS{' '}
              {number(
                video.calibration.description.fit.all_control_rms_px,
                3,
                ' px',
              )}
              . Four points can fit exactly; this is not independent accuracy
              validation.
            </p>
            <p>{video.calibration.measurement_note}</p>
            <button
              type="button"
              onClick={() =>
                mutate(
                  `/api/cctv/videos/${video.id}/calibration`,
                  null,
                  'DELETE',
                )
              }
            >
              Remove for future analyses
            </button>
          </div>
        )}
        <p className="subdued">
          Changes affect new analyses only. Start a new run to use this version.
          Existing frames and incidents are immutable.
        </p>
      </form>
    </div>
  );
}

/** Display stored incident screenshots in a keyboard-managed native dialog, never fabricated preview imagery. */
export function EvidenceDialog({ event, close }) {
  const dialog = useRef(null);
  useEffect(() => {
    if (event && !dialog.current.open) dialog.current.showModal();
  }, [event]);
  if (!event) return null;
  return (
    <dialog
      className="evidence-dialog"
      ref={dialog}
      onCancel={close}
      onClick={(click) => {
        if (click.target === dialog.current) close();
      }}
    >
      <div className="section-title">
        <h2>Incident evidence · {clock(event.timestamp_s)}</h2>
        <button onClick={close} aria-label="Close evidence">
          Close
        </button>
      </div>
      <img
        src={event.evidence_url}
        alt={`Stored evidence from ${event.filename}, frame ${event.frame_number}, ${event.risk_level}`}
      />
      <div className="evidence-caption">
        <div>
          <strong>
            {event.filename} · Frame {event.frame_number}
          </strong>
          <p>
            {event.reliability}. Detector confidence is not incident
            probability.
          </p>
        </div>
        <a href={event.evidence_url} download>
          Download screenshot
          <Icon name="download" />
        </a>
      </div>
    </dialog>
  );
}

/** Filter persistent history and navigate exact stored timestamps, including events from prior analysis sessions. */
export function EventHistory({
  events,
  session,
  onIncident,
  showEvidence,
  onError,
}) {
  const [level, setLevel] = useState('ALL');
  const [query, setQuery] = useState('');
  const [scope, setScope] = useState('current');
  const [allEvents, setAllEvents] = useState([]);
  useEffect(() => {
    if (scope !== 'all') return undefined;
    const controller = new AbortController();
    request('/api/cctv/incidents', { signal: controller.signal })
      .then(setAllEvents)
      .catch((failure) => {
        if (failure.name !== 'AbortError') onError(failure.message);
      });
    return () => controller.abort();
  }, [scope, events.length]);
  const selected = (scope === 'all' ? allEvents : events).filter(
    (event) =>
      (level === 'ALL' || event.risk_level === level) &&
      `${event.filename} ${event.worker_id || ''} ${event.forklift_id || ''} ${event.classification}`
        .toLowerCase()
        .includes(query.toLowerCase()),
  );
  return (
    <section className="history-section">
      <div className="section-title">
        <h2>Incident investigation</h2>
        <div className="export-actions">
          {session && (
            <>
              <a href={`/api/cctv/sessions/${session.id}/export/json`} download>
                Session JSON
                <Icon name="download" />
              </a>
              <a href={`/api/cctv/sessions/${session.id}/export/csv`} download>
                Session CSV
                <Icon name="download" />
              </a>
            </>
          )}
        </div>
      </div>
      <div className="history-filters">
        <label>
          History scope
          <select
            value={scope}
            onChange={(event) => setScope(event.target.value)}
          >
            <option value="current">Selected analysis</option>
            <option value="all">All retained analyses</option>
          </select>
        </label>
        <label>
          Risk filter
          <select
            value={level}
            onChange={(event) => setLevel(event.target.value)}
          >
            {['ALL', 'HIGH', 'CAUTION', 'UNKNOWN', 'LOW'].map((value) => (
              <option key={value} value={value}>
                {value}
              </option>
            ))}
          </select>
        </label>
        <label className="history-search">
          Search incidents
          <input
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder="Source, object ID or event"
          />
        </label>
      </div>
      <div
        className="local-table"
        tabIndex="0"
        role="region"
        aria-label="Persistent incident history"
      >
        <table>
          <thead>
            <tr>
              <th>Video time</th>
              <th>Source / session</th>
              <th>Objects</th>
              <th>Event</th>
              <th>Separation / TTC</th>
              <th>Risk</th>
              <th>Evidence</th>
            </tr>
          </thead>
          <tbody>
            {selected.map((event) => (
              <tr key={event.id}>
                <td>
                  <button
                    className="time-link"
                    onClick={() => onIncident(event)}
                  >
                    {clock(event.timestamp_s)}
                  </button>
                  <small>Frame {event.frame_number}</small>
                </td>
                <td>
                  {event.filename}
                  <small>{event.session_id.slice(0, 8)}</small>
                </td>
                <td>
                  {[event.forklift_id, event.worker_id]
                    .filter(Boolean)
                    .join(' / ') || 'Scene coverage'}
                </td>
                <td>
                  {event.classification}
                  <small>{event.reliability}</small>
                </td>
                <td>
                  {number(event.assessment.current_center_distance_m, 2, ' m')}{' '}
                  / {contactTime(event.assessment)}
                </td>
                <td>
                  <RiskLabel level={event.risk_level} />
                </td>
                <td>
                  <button onClick={() => showEvidence(event)}>
                    View evidence
                  </button>
                </td>
              </tr>
            ))}
            {!selected.length && (
              <tr>
                <td colSpan="7" className="table-empty">
                  No incidents match this scope. Process a video to record
                  actual assessment transitions.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
      <p className="subdued">
        JSON/CSV exports include the entire selected session, not only this
        table's filtered rows. LOW is not a safety guarantee.
      </p>
    </section>
  );
}

/** Present actual retained source metadata and an explicit, scoped cleanup workflow. */
export function SourceLibrary({ library, selectVideo, removeVideo, busy }) {
  return (
    <section className="library-section">
      <div className="section-title">
        <h2>Recorded video library</h2>
        <span>{library?.videos.length || 0} sources · local storage</span>
      </div>
      <div
        className="local-table"
        tabIndex="0"
        role="region"
        aria-label="Uploaded video library"
      >
        <table>
          <thead>
            <tr>
              <th>Video</th>
              <th>Resolution</th>
              <th>Duration / FPS</th>
              <th>Size</th>
              <th>Calibration</th>
              <th>Actions</th>
            </tr>
          </thead>
          <tbody>
            {library?.videos.map((video) => (
              <tr key={video.id}>
                <td>
                  {video.name}
                  <small>{new Date(video.created_utc).toLocaleString()}</small>
                </td>
                <td>{video.metadata.resolution.join(' × ')}</td>
                <td>
                  {clock(video.metadata.duration_s)} /{' '}
                  {number(video.metadata.fps, 2)}
                </td>
                <td>{bytes(video.metadata.size_bytes)}</td>
                <td>
                  {video.calibration
                    ? 'User measured · unverified'
                    : 'Uncalibrated'}
                </td>
                <td>
                  <div className="row-actions">
                    <button onClick={() => selectVideo(video.id)}>Open</button>
                    <button disabled={busy} onClick={() => removeVideo(video)}>
                      Delete
                    </button>
                  </div>
                </td>
              </tr>
            ))}
            {!library?.videos.length && (
              <tr>
                <td colSpan="6" className="table-empty">
                  No uploaded videos. Use Upload CCTV or drop a file into the
                  monitor.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
      <p className="subdued">
        Delete removes only the selected uploaded copy and its analyses,
        screenshots and incidents. Original files and previous benchmark
        datasets are not modified.
      </p>
    </section>
  );
}
