import React, { useEffect, useRef, useState } from 'react';
import { humanize, measurement, previewPoint, ttcText } from '../presentation';
import { Icon, PanelHeading, RiskLabel } from './Shared';

/** Display actual backend JPEGs; synthetic contact trails use only the supplied calibrated observations. */
export function CameraView({ state, loading }) {
  const [failed, setFailed] = useState(false);
  useEffect(() => setFailed(false), [state?.session_id, state?.frame_url]);
  const simulation = state?.mode === 'simulation';
  const [width, height] = state?.metadata.resolution || [1280, 720];
  const hasFrame = state?.frame_url && !failed;
  return <section className="panel camera-panel" aria-labelledby="camera-title">
    <div className="panel-heading"><h2 id="camera-title">Camera view</h2><span className="panel-meta">{hasFrame ? `${Math.round(width)} × ${Math.round(height)}` : loading ? 'Connecting' : 'No frames'}</span></div>
    <div className="camera-stage">
      {hasFrame ? <>
        <img src={state.frame_url} alt={simulation ? 'Existing synthetic warehouse camera renderer, not neural detections' : 'Actual video frame with person/forklift detections, tracker IDs and pixel motion trails'} onError={() => setFailed(true)} />
        {simulation && state.calibrated && <svg className="camera-trails" viewBox={`0 0 ${width} ${height}`} aria-label="Observed simulated contact trails">
          {state.objects.map(object => {
            const pixels = object.observed_path.map(item => previewPoint(item.position_m, state.calibration?.floor_to_image)).filter(Boolean);
            return <polyline key={object.id} className={object.label === 'forklift' ? 'forklift' : 'person'} points={pixels.map(point => point.join(',')).join(' ')} />;
          })}
        </svg>}
        <span className="frame-context">{simulation ? 'Simulation · exact identities' : 'Video detections · local model'}</span>
        {!state.evidence_current && <span className="historical-label">{state.status === 'starting' ? 'Awaiting a fresh frame' : 'Historical snapshot · not current evidence'}</span>}
      </> : <div className="preview-empty"><Icon name="monitor" /><h3>{failed ? 'Camera preview unavailable' : loading ? 'Connecting to the local source' : 'No source running'}</h3><p>{failed ? 'Check the backend and start a new run to retry.' : 'Select a source in the header, then start a run.'}</p></div>}
    </div>
    <div className="view-caption"><span>{simulation ? 'Schematic camera · synthetic IDs, no detector boxes' : state?.provenance || 'No video source running'}</span><span>{state?.timestamp_s === null || !state ? '—' : measurement(state.timestamp_s, 1, ' s')}<span className="caption-divider">/</span>Frame {state?.frame_number || '—'}</span></div>
  </section>;
}

/** Render an honest metric plan, reusing observed/predicted backend paths and known synthetic warehouse bays. */
export function FloorMap({ state }) {
  const available = state?.calibrated && state.mode === 'simulation';
  const stage = useRef(null);
  const [labelSize, setLabelSize] = useState(17);
  useEffect(() => {
    if (!available || !stage.current) return undefined;
    const observer = new ResizeObserver(entries => {
      const bounds = entries[0].contentRect;
      const scale = Math.min(Math.max(360, bounds.width), bounds.height) / 440;
      if (scale > 0) setLabelSize(Math.max(13, 12.5 / scale));
    });
    observer.observe(stage.current);
    return () => observer.disconnect();
  }, [available]);
  const point = position => [104 + position[0] * 19, 392 - position[1] * 19];
  const path = positions => positions.map(position => point(position).join(',')).join(' ');
  return <section className="panel floor-panel" aria-labelledby="floor-title">
    <div className="panel-heading"><h2 id="floor-title">Floor map</h2><span className="panel-meta">{available ? '12 × 18 m · virtual' : 'Uncalibrated'}</span></div>
    {available ? <div className="map-stage" ref={stage} tabIndex="0" role="region" aria-label="Metric warehouse floor diagram, horizontally scrollable on small screens">
      {!state.evidence_current && <span className="map-history">Historical positions · forecasts withheld</span>}
      <svg className="floor-map metric-map" style={{ '--map-label-size': `${labelSize}px` }} viewBox="0 0 440 440" role="img" aria-label="Synthetic metric warehouse floor: solid observed trails, dashed forecasts, footprints and predicted conflict markers">
        <defs><marker id="prediction-arrow" markerWidth="7" markerHeight="7" refX="6" refY="3" orient="auto" markerUnits="strokeWidth"><path d="M0 0L6 3L0 6" fill="none" stroke="context-stroke" /></marker></defs>
        <rect x="104" y="50" width="228" height="342" className="floor-boundary" />
        {Array.from({ length: 13 }, (_, index) => <line key={`vertical-${index}`} x1={104 + index * 19} y1="50" x2={104 + index * 19} y2="392" className={index % 3 ? 'grid-minor' : 'grid-major'} />)}
        {Array.from({ length: 19 }, (_, index) => <line key={`horizontal-${index}`} x1="104" y1={50 + index * 19} x2="332" y2={50 + index * 19} className={index % 3 ? 'grid-minor' : 'grid-major'} />)}
        {[0, 10.75].flatMap(horizontal => [2, 7, 12].map(vertical => {
          const [left, top] = point([horizontal, vertical + 3]);
          return <rect key={`${horizontal}-${vertical}`} x={left} y={top} width={1.25 * 19} height={3 * 19} className="warehouse-bay" />;
        }))}
        {[0, 3, 6, 9, 12].map(value => <text key={value} x={104 + value * 19} y="416" textAnchor="middle" className="axis-label">{value}</text>)}
        {[0, 3, 6, 9, 12, 15, 18].map(value => <text key={value} x="88" y={397 - value * 19} textAnchor="end" className="axis-label">{value}</text>)}
        <text x="218" y="432" textAnchor="middle" className="axis-label">x (m)</text><text x="58" y="40" className="axis-label">y (m)</text>
        {state.objects.map(object => {
          if (!object.position_m) return null;
          const [horizontal, vertical] = point(object.position_m);
          const predictions = object.predictions.filter(item => item.reliable && item.position_m);
          const forklift = object.label === 'forklift';
          const radius = (forklift ? state.config.forklift_radius_m : state.config.pedestrian_radius_m) * 19;
          return <g key={object.id} className={`map-object ${forklift ? 'forklift' : 'person'} ${object.observed ? '' : 'missing-object'}`}>
            <polyline points={path(object.observed_path.map(item => item.position_m))} className="observed-path" />
            {state.metric_live && predictions.length > 0 && <polyline points={path([object.position_m, ...predictions.map(item => item.position_m)])} className="predicted-path" markerEnd="url(#prediction-arrow)" />}
            {state.metric_live && predictions.map(item => { const [futureX, futureY] = point(item.position_m); return <circle key={item.horizon_s} cx={futureX} cy={futureY} r="2.5" className="forecast-point"><title>{object.id} +{item.horizon_s} s</title></circle>; })}
            <circle cx={horizontal} cy={vertical} r={radius} className="footprint" />
            {forklift ? <rect x={horizontal - 5} y={vertical - 7} width="10" height="14" className="object-position" /> : <circle cx={horizontal} cy={vertical} r="5" className="object-position" />}
            <text x={horizontal + (forklift ? -14 : 14)} y={vertical + 22} textAnchor={forklift ? 'end' : 'start'} className="object-label">{object.id}{object.observed ? '' : ' · lost'}</text>
          </g>;
        })}
        {state.metric_live && state.risk.pairs.filter(pair => pair.predicted_conflict_midpoint_m).map(pair => {
          const [horizontal, vertical] = point(pair.predicted_conflict_midpoint_m);
          return <g key={`${pair.forklift_id}-${pair.pedestrian_id}`} className="conflict-marker"><circle cx={horizontal} cy={vertical} r="12" /><path d={`M${horizontal - 4} ${vertical - 4}l8 8m0-8-8 8`} /><title>Predicted conflict midpoint, not a measured impact</title></g>;
        })}
      </svg>
    </div> : <div className="map-empty"><Icon name="calibration" /><h3>No verified floor calibration</h3><p>{state?.mode === 'video' ? 'Pixel tracks remain in the camera view. Metric positions, speed and forecasts are unavailable.' : 'Start a simulation with virtual calibration enabled to view metric observations.'}</p><RiskLabel /></div>}
    <div className="map-legend"><span><i className="legend-line" />Observed</span><span><i className="legend-line dashed" />Predicted</span><span><i className="legend-dot forklift-dot" />Forklift</span><span><i className="legend-dot person-dot" />Person</span></div>
  </section>;
}

/** Put primary telemetry in one compact strip; absent inference in simulation is not zero latency. */
export function Telemetry({ state }) {
  const current = state?.evidence_current;
  return <section className="telemetry" aria-label="Current telemetry">
    <div><span>Processing FPS</span><strong>{measurement(current ? state.metrics.end_to_end_fps : null, 1)}</strong></div>
    <div><span>Inference</span><strong>{measurement(current ? state.metrics.inference_ms : null, 1)}<small>{!current || state.metrics.inference_ms == null ? '' : ' ms'}</small></strong></div>
    <div><span>Active objects</span><strong>{current ? state.metrics.active_objects ?? '—' : '—'}</strong></div>
    <div className="risk-summary" role="status" aria-live="polite" aria-atomic="true" aria-label="Current experimental risk"><span>Risk</span><RiskLabel level={state?.risk.level} /><span className="sr-only">{state?.risk.reasons.map(humanize).join(' · ') || 'No observations'}. LOW does not mean safe.</span></div>
  </section>;
}

/** Expose extra timings and pair geometry as compact evidence, not another decorative metrics-card row. */
export function MonitorContext({ state }) {
  const pair = state?.risk.pairs[0];
  return <div className="monitor-context"><span>{state?.mode === 'simulation' ? 'Simulated contacts · inference not run' : 'Detected pixels · metric estimates withheld'}</span>
    <span>Backend {measurement(state?.evidence_current ? state.metrics.backend_fps : null, 1, ' FPS')}<span className="context-dot">·</span>RAM {measurement(state?.evidence_current ? state.metrics.rss_mb : null, 0, ' MiB')}</span>
    {pair && <span>Separation {measurement(pair.current_center_distance_m, 2, ' m')}<span className="context-dot">·</span>TCA {measurement(pair.tca_s, 2, ' s')}<span className="context-dot">·</span>TTC {ttcText(pair)}</span>}
  </div>;
}
