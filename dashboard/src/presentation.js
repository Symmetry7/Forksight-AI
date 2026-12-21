export const HORIZONS = [0.5, 1, 2, 3];

/** Format absent/nonfinite measurements as unavailable, never as a fictitious zero. */
export function measurement(value, digits = 2, suffix = '') {
  return typeof value === 'number' && Number.isFinite(value) ? `${value.toFixed(digits)}${suffix}` : '—';
}

/** Fail closed before rendering disconnected, stalled, paused or otherwise noncurrent evidence. */
export function presentState(state, connected, lastReceivedAt, now = Date.now()) {
  if (!state) return null;
  const reason = !connected ? 'dashboard_connection_lost' : now - lastReceivedAt > 1800
    ? 'dashboard_evidence_stale' : state.status !== 'running' ? `${state.status}_historical_evidence_only`
      : !state.metric_live || state.evidence_age_s > 1.5 ? 'stale_backend_observations' : null;
  if (!reason) return { ...state, evidence_current: true };
  return { ...state, evidence_current: false, metric_live: false,
    risk: { level: 'UNKNOWN', reasons: [reason], pairs: [] },
    objects: state.objects.map(object => ({ ...object, reliable: false, speed_m_s: null,
      velocity_m_s: null, predictions: [], reasons: [reason] })) };
}

/** Explain missing TTC differently for valid no-contact predictions and unavailable evidence. */
export function ttcText(pair, field = 'ttc_s') {
  if (!pair || pair.level === 'UNKNOWN') return 'Unavailable';
  if (pair[field] === null || pair[field] === undefined) return 'No contact ≤3 s';
  return measurement(pair[field], 2, ' s');
}

/** Translate internal audit reasons into readable labels without deleting their meaning. */
export function humanize(value) {
  return String(value || '').replaceAll('_', ' ');
}

/** Read event identities only from recorded pair evidence, never from invented example rows. */
export function eventObjectIds(event) {
  return [...new Set((event.pairs || []).flatMap(pair => [pair.forklift_id, pair.pedestrian_id]).filter(Boolean))];
}

/** Make backend reason codes readable without manufacturing aisle-entry or detection events. */
export function eventDescription(event) {
  const pair = event.pairs?.find(item => item.level === event.level);
  const reasons = pair?.reasons?.length ? pair.reasons : event.reasons || [];
  if (event.level === 'UNKNOWN' && pair && reasons.some(reason => reason.includes('missing_or_unreliable_motion'))) {
    return 'Object motion unavailable or unreliable';
  }
  const descriptions = {
    possible_footprint_contact_soon: 'Possible footprint contact within HIGH threshold',
    possible_footprint_contact_within_horizon: 'Possible footprint contact within prediction horizon',
    uncertainty_adjusted_near_miss_margin: 'Uncertainty envelope enters caution margin',
    no_modelled_conflict_within_horizon_not_a_safety_guarantee: 'No modelled conflict · not a safety guarantee',
    supplied_objects_only_not_scene_coverage: 'Supplied-object assessment · scene coverage unverified',
    unknown_pairs_present: 'Pair assessment unavailable or unreliable',
    no_observations: 'Awaiting observations',
    no_supplied_cross_class_pairs_not_evidence_of_safety: 'No reliable forklift/person pair · not evidence of safety',
  };
  return reasons.map(reason => descriptions[reason] || humanize(reason)).join(' · ') || 'Assessment unavailable';
}

/** Name selected sources from the backend catalog while keeping simulation a distinct input type. */
export function sourceLabel(config, catalog) {
  if (!config) return 'No active source';
  if (config.mode === 'simulation') return 'Warehouse simulation';
  if (config.source_id === 'webcam') return `Webcam ${config.camera_index}`;
  return catalog?.sources.find(source => source.id === config.source_id)?.label || humanize(config.source_id);
}

/** Encode the source selector without coupling its draft selection to existing frame provenance. */
export function sourceKey(config) {
  return config.mode === 'simulation' ? 'simulation' : `video:${config.source_id}`;
}

/** Project already-calibrated observations for a display overlay using the backend's supplied matrix only. */
export function previewPoint(point, matrix) {
  if (!Array.isArray(point) || !Array.isArray(matrix) || matrix.length !== 3) return null;
  const denominator = matrix[2][0] * point[0] + matrix[2][1] * point[1] + matrix[2][2];
  if (!Number.isFinite(denominator) || Math.abs(denominator) < 1e-10) return null;
  const projected = [0, 1].map(row => (matrix[row][0] * point[0] + matrix[row][1] * point[1] + matrix[row][2]) / denominator);
  return projected.every(Number.isFinite) ? projected : null;
}
