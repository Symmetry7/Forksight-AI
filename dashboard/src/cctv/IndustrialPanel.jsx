import React, { useState } from 'react';
import { RiskLabel } from '../components/Shared';
import { number } from './format';
import { parseZones } from './options';

export function IndustrialPanel({ frame, video }) {
  const counts = frame?.counts;
  const hull = video?.calibration?.description.floor_support_hull_m;
  const reliable = frame?.objects.filter(object => object.observed && object.reliable && object.position_m) || [];
  const xs = hull?.map(point => point[0]) || [0, 1];
  const ys = hull?.map(point => point[1]) || [0, 1];
  const left = Math.min(...xs), top = Math.min(...ys);
  const width = Math.max(...xs) - left, height = Math.max(...ys) - top;
  return <section className="inspector-section industrial-panel">
    <div className="section-title"><h2>Industrial observations</h2><span>Matching frame only</span></div>
    <dl className="pair-measurements">
      {[['Visible equipment', counts?.visible_assets], ['Hazard-category equipment', counts?.visible_hazardous_assets], ['Moving equipment', counts?.moving_assets],
        ['Motion unknown', counts?.assets_with_unknown_motion], ['Workers in zones', counts?.workers_in_zones],
        ['Workers at risk', counts?.workers_at_risk], ['Active risk events', counts?.active_risk_events]].map(([label, value]) =>
        <div key={label}><dt>{label}</dt><dd>{value ?? '—'}</dd></div>)}
    </dl>
    {counts && <details><summary>Cumulative confirmed tracks</summary>
      <dl className="pair-measurements">{Object.entries(counts.confirmed_tracks_by_class).filter(([, value]) => value > 0).map(([label, value]) =>
        <div key={label}><dt>{label.replaceAll('_', ' ')}</dt><dd>{value}</dd></div>)}</dl>
      <p className="subdued">{counts.scope}</p>
    </details>}
    {frame?.worker_risks?.length > 0 && <details><summary>Worker investigation</summary>
      {frame.worker_risks.map(worker => <div className="worker-risk-row" key={worker.worker_id}>
        <strong>{worker.worker_id}</strong><RiskLabel level={worker.level} />
        <span title={worker.reasons.join(', ')}>{worker.hazard_ids.join(' / ') || 'No supported hazard pair'}</span>
      </div>)}
    </details>}
    <details><summary>Calibrated floor map</summary>
      {hull && frame?.calibration_version && width > 0 && height > 0 ? <>
        <svg className="industrial-floor-map" viewBox={`${left - 1} ${top - 1} ${width + 2} ${height + 2}`} role="img" aria-label="Measured floor support and reliable tracked positions in metres">
          <polygon points={hull.map(point => point.join(',')).join(' ')} />
          {reliable.map(object => <g key={object.id}>
            <circle cx={object.position_m[0]} cy={object.position_m[1]} r={Math.max(width, height) / 70} />
            <text x={object.position_m[0] + .2} y={object.position_m[1]} fontSize={Math.max(width, height) / 22}>{object.id}</text>
            <title>{object.id}: {number(object.speed_m_s, 2, ' m/s')}; user calibration unverified</title>
          </g>)}
        </svg><p className="subdued">User-measured floor; unverified. Only reliable ground contacts are shown.</p>
      </> : <p className="subdued">Metric map unavailable without matching calibrated evidence. Camera cuts invalidate the mapping.</p>}
    </details>
  </section>;
}

export function IndustrialSettings({ options, setOptions }) {
  const [draft, setDraft] = useState(JSON.stringify(options.zones || [], null, 2));
  const [error, setError] = useState('');
  function apply() {
    try {
      const zones = parseZones(draft);
      setOptions({ ...options, zones });
      setError('');
    } catch (failure) { setError(failure.message); }
  }
  return <section className="analysis-settings">
    <div className="section-title"><h2>Measured hazard zones</h2><span>New analyses only</span></div>
    <p>Configure convex polygons in measured floor metres. Supported kinds: restricted_machinery, overhead_exclusion, crossing, obstructed_path.
      The backend checks geometry and calibration support. Overhead zones are configured ground exclusions, not inferred load heights.</p>
    <label className="industrial-zone-editor">Zone configuration (JSON)
      <textarea aria-label="Zone configuration JSON" value={draft} onChange={event => setDraft(event.target.value)} rows="7" spellCheck="false" />
    </label>
    <p className="subdued">Each zone needs a unique id, kind, points_m containing 3–16 ordered convex corners, and plane_confirmed.
      Keep [] when measured zones are unavailable. Unconfirmed planes remain UNKNOWN.</p>
    <button onClick={apply}>Apply zones to new analyses</button>
    {error && <p role="alert">{error}</p>}
    <p className="subdued">{options.zones?.length || 0} configured zones. Broader equipment labels require a separately trained, hash-registered model;
      the current V1 checkpoint supports person and forklift only.</p>
  </section>;
}
