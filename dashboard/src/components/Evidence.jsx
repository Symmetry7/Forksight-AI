import React, { useEffect, useState } from 'react';
import { HORIZONS, eventDescription, eventObjectIds, humanize, measurement, sourceLabel, ttcText } from '../presentation';
import { Icon, PanelHeading, RiskLabel } from './Shared';

/** Preserve the existing object table with metric quality explicit and identities traced to their backend source. */
export function ObjectTable({ state }) {
  return <section className="panel"><PanelHeading title="Object observations"><span className="panel-meta">Session-local IDs</span></PanelHeading>
    <div className="table-wrap" tabIndex="0" role="region" aria-label="Object observations table"><table><thead><tr><th>ID / class</th><th>Confidence</th><th>Speed</th><th>Position (x, y) m</th><th>Observation status</th></tr></thead><tbody>
      {(state?.objects || []).map(object => <tr key={object.id}><td><span className={`class-mark ${object.label}`} />{object.id}<span className="secondary-cell">{object.label === 'pedestrian' ? 'Person' : 'Forklift'}</span></td><td>{measurement(object.confidence, 2)}</td><td>{measurement(object.speed_m_s, 2, ' m/s')}</td><td>{object.position_m ? object.position_m.map(value => measurement(value)).join(', ') : '—'}</td><td>{object.reliable ? 'Current · within model assumptions' : <span className="unknown-text">UNKNOWN · {humanize(object.reasons[0] || 'unreliable')}</span>}</td></tr>)}
      {!state?.objects.length && <tr><td colSpan="5" className="empty-row">No current identities. An empty detection set is not evidence of safety.</td></tr>}
    </tbody></table></div></section>;
}

/** Preserve nominal/envelope TTC and every existing forecast horizon as inspectable backend evidence. */
export function PairDetails({ state }) {
  return <section className="panel"><PanelHeading title="Pair analysis"><span className="panel-meta">3 s horizon · circular footprints</span></PanelHeading>
    <div className="table-wrap" tabIndex="0" role="region" aria-label="Pair analysis table"><table><thead><tr><th>Forklift / person</th><th>Risk</th><th>Separation</th><th>TCA</th><th>Minimum separation</th><th>Nominal TTC</th><th>Envelope TTC</th></tr></thead><tbody>
      {(state?.risk.pairs || []).map(pair => <tr key={`${pair.forklift_id}-${pair.pedestrian_id}`}><td>{pair.forklift_id} / {pair.pedestrian_id}</td><td><RiskLabel level={pair.level} /></td><td>{measurement(pair.current_center_distance_m, 2, ' m')}</td><td>{measurement(pair.tca_s, 2, ' s')}</td><td>{measurement(pair.minimum_center_distance_m, 2, ' m')}</td><td>{ttcText(pair)}</td><td>{ttcText(pair, 'uncertainty_ttc_s')}</td></tr>)}
      {!state?.risk.pairs.length && <tr><td colSpan="7" className="empty-row">UNKNOWN · no reliable, calibrated cross-class pair available</td></tr>}
    </tbody></table></div>
    <details className="forecast-details"><summary>Forecast coordinates at all four horizons</summary><div className="table-wrap" tabIndex="0" role="region" aria-label="Forecast coordinates table"><table><thead><tr><th>Identity</th>{HORIZONS.map(horizon => <th key={horizon}>+{horizon} s (x, y) m</th>)}</tr></thead><tbody>
      {(state?.objects || []).map(object => <tr key={object.id}><td>{object.id}</td>{HORIZONS.map(horizon => { const prediction = object.predictions.find(item => item.horizon_s === horizon); return <td key={horizon}>{prediction?.reliable && prediction.position_m ? prediction.position_m.map(value => measurement(value)).join(', ') : 'Unavailable'}</td>; })}</tr>)}
    </tbody></table></div></details>
  </section>;
}

/** Render only recorded transition events, with actual pair IDs/measurements and optional client-side inspection filters. */
export function EventLog({ events, compact = false, onAllEvents }) {
  const [level, setLevel] = useState('ALL');
  const [search, setSearch] = useState('');
  const [rowLimit, setRowLimit] = useState(() => window.matchMedia('(min-width: 901px) and (max-height: 820px)').matches ? 2 : 3);
  useEffect(() => {
    const query = window.matchMedia('(min-width: 901px) and (max-height: 820px)');
    const update = () => setRowLimit(query.matches ? 2 : 3);
    query.addEventListener('change', update);
    return () => query.removeEventListener('change', update);
  }, []);
  const filtered = [...events].reverse().filter(event => (level === 'ALL' || event.level === level)
    && `${eventObjectIds(event).join(' ')} ${eventDescription(event)}`.toLowerCase().includes(search.toLowerCase()));
  const displayed = compact ? filtered.slice(0, rowLimit) : filtered;
  return <section className={`panel event-panel ${compact ? 'compact-events' : ''}`}><PanelHeading title="Event log"><div className="panel-actions">{compact && <button className="text-button" onClick={onAllEvents}>View all events<Icon name="arrow" /></button>}<a className="text-action" href="/api/events/export" download><Icon name="download" /><span>Export JSON</span></a></div></PanelHeading>
    {!compact && <div className="event-filters"><label className="field inline-field"><span>Risk</span><select value={level} onChange={event => setLevel(event.target.value)}>{['ALL', 'LOW', 'CAUTION', 'HIGH', 'UNKNOWN'].map(value => <option key={value} value={value}>{value === 'ALL' ? 'All levels' : value}</option>)}</select></label><label className="search-field"><Icon name="search" /><input aria-label="Search events" placeholder="Search IDs or events" value={search} onChange={event => setSearch(event.target.value)} /></label><span className="panel-meta">{filtered.length} of {events.length} recorded transitions</span></div>}
    <p className="table-scroll-hint" id="event-scroll-hint">Scroll horizontally to inspect event details · risk stays visible</p>
    <div className="table-wrap event-table" tabIndex="0" role="region" aria-label="Experimental event log table" aria-describedby="event-scroll-hint"><table><thead><tr><th>{compact ? 'Time' : 'Time / capture'}</th><th>Objects</th><th>Event</th>{!compact && <th>Measurements</th>}<th>Risk</th></tr></thead><tbody>
      {displayed.map(event => {
        const pair = event.pairs?.find(item => item.level === event.level);
        const time = new Date(event.wall_time_utc);
        return <tr key={event.event_id}><td className="time-cell" title={`Capture time: ${measurement(event.timestamp_s, 1, ' s')}`}><span>{Number.isNaN(time.getTime()) ? '—' : time.toLocaleTimeString(undefined, { hour12: false })}</span>{!compact && <span className="secondary-cell">{measurement(event.timestamp_s, 1, ' s')}</span>}</td><td>{eventObjectIds(event).join(', ') || '—'}</td><td title={(pair?.reasons || event.reasons || []).map(humanize).join(' · ')}>{eventDescription(event)}{!compact && <span className="secondary-cell">{event.mode === 'simulation' ? 'Simulated' : 'Detected'} · {event.status}</span>}</td>{!compact && <td>{pair ? `Separation ${measurement(pair.current_center_distance_m, 2, ' m')} · TTC ${ttcText(pair)}` : 'Unavailable'}</td>}<td><RiskLabel level={event.level} /></td></tr>;
      })}
      {!displayed.length && <tr><td colSpan={compact ? 4 : 5} className="empty-row">{events.length ? 'No recorded events match these filters.' : 'No events recorded. Start a run to record experimental risk and session-state transitions.'}</td></tr>}
    </tbody></table></div>
    {!compact && <p className="section-note">Last 250 transitions · local memory only · reset on a new run · no physical notification</p>}
  </section>;
}

/** Keep all research limitations available without overwhelming the monitor's primary camera workflow. */
export function ValidationLimits({ catalog }) {
  return <section className="validation-limits"><h2>Validation limits</h2><ul>{(catalog?.limitations || []).map(text => <li key={text}>{text}</li>)}</ul></section>;
}

/** Show actual source/calibration/performance evidence rather than fabricated business KPI cards. */
export function Overview({ state, catalog }) {
  return <><section className="panel"><PanelHeading title="Session overview"><RiskLabel level={state?.risk.level} /></PanelHeading><dl className="session-facts">
    <div><dt>Active source</dt><dd>{sourceLabel(state?.config, catalog)}</dd></div><div><dt>Evidence</dt><dd>{state?.provenance || 'No source running'}</dd></div><div><dt>Session ID</dt><dd>{state?.session_id || '—'}</dd></div><div><dt>Calibration</dt><dd>{state?.calibrated ? 'Validated synthetic plane only' : 'No verified metric calibration'}</dd></div><div><dt>Backend throughput</dt><dd>{measurement(state?.evidence_current ? state.metrics.backend_fps : null, 1, ' FPS')}</dd></div><div><dt>Process RAM</dt><dd>{measurement(state?.evidence_current ? state.metrics.rss_mb : null, 0, ' MiB')}</dd></div>
  </dl></section><ObjectTable state={state} /><PairDetails state={state} /><ValidationLimits catalog={catalog} /></>;
}

/** Inspect supplied calibration evidence and change only the existing virtual-calibration run setting. */
export function Calibration({ state, config, setConfig, busy, start }) {
  const calibration = state?.calibration;
  return <><section className="panel"><PanelHeading title="Floor calibration"><span className="panel-meta">{calibration ? 'Synthetic plane only' : 'Unavailable'}</span></PanelHeading><div className="calibration-content"><div><h3>{calibration ? 'Virtual calibration is available' : 'No verified floor calibration'}</h3><p>A simulation homography cannot calibrate unrelated video. No real-world metric precision or safety coverage is established.</p><dl className="calibration-facts"><div><dt>Camera</dt><dd>{calibration?.camera_id || '—'}</dd></div><div><dt>Image dimensions</dt><dd>{calibration?.image_size?.join(' × ') || '—'}</dd></div><div><dt>Units</dt><dd>{calibration?.units || 'Unavailable'}</dd></div><div><dt>Provenance</dt><dd>{calibration?.provenance || 'Unverified / unavailable'}</dd></div></dl></div><div className="calibration-control"><label className="checkbox"><input type="checkbox" checked={config.calibration_enabled} disabled={config.mode !== 'simulation'} onChange={event => setConfig({ ...config, calibration_enabled: event.target.checked })} />Use virtual calibration</label><p className="field-note">Applies only to a new simulation run. Video metric estimates always remain unavailable.</p><button className="primary" disabled={busy || config.mode !== 'simulation'} onClick={start}><Icon name="restart" />Apply calibration and restart</button></div></div></section>
    {calibration && <section className="panel"><PanelHeading title="Calibration evidence" /><div className="calibration-content matrix-content"><div><h3>Floor-to-image homography</h3><table className="matrix" aria-label="Floor to image homography"><tbody>{calibration.floor_to_image.map((row, index) => <tr key={index}>{row.map((value, column) => <td key={column}>{measurement(value, 5)}</td>)}</tr>)}</tbody></table></div><div><h3>Fit diagnostics from backend</h3><dl className="fit-facts">{Object.entries(calibration.fit).map(([name, value]) => <div key={name}><dt>{humanize(name)}</dt><dd>{typeof value === 'number' ? measurement(value, 5) : JSON.stringify(value)}</dd></div>)}</dl></div></div></section>}
  </>;
}
