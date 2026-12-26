/** Show unavailable measurements explicitly instead of converting missing data to zero. */
export function number(value, digits = 1, suffix = '') {
  return typeof value === 'number' && Number.isFinite(value) ? `${value.toFixed(digits)}${suffix}` : '—';
}

/** Format decoded-video timestamps for navigation, preserving sub-second evidence positions. */
export function clock(seconds) {
  if (!Number.isFinite(seconds) || seconds < 0) return '—';
  return `${Math.floor(seconds / 60).toString().padStart(2, '0')}:${(seconds % 60).toFixed(2).padStart(5, '0')}`;
}

/** Display file/storage size using consistent binary units. */
export function bytes(value) {
  return Number.isFinite(value) ? value >= 1024 ** 3 ? `${(value / 1024 ** 3).toFixed(2)} GiB` : `${(value / 1024 ** 2).toFixed(1)} MiB` : '—';
}

/** Turn FastAPI validation details into actionable text without exposing arbitrary server paths. */
export function detail(value) {
  return Array.isArray(value) ? value.map(item => item.msg).join('; ') : typeof value === 'string' ? value : 'The request could not complete.';
}

/** Convert a click in a letterboxed camera canvas to original-image pixels, rejecting clicks outside the image. */
export function imagePoint(clientX, clientY, bounds, resolution) {
  const [width, height] = resolution;
  const scale = Math.min(bounds.width / width, bounds.height / height);
  const horizontal = (clientX - bounds.left - (bounds.width - width * scale) / 2) / scale;
  const vertical = (clientY - bounds.top - (bounds.height - height * scale) / 2) / scale;
  return horizontal >= 0 && vertical >= 0 && horizontal <= width - 1 && vertical <= height - 1 ? [horizontal, vertical] : null;
}

/** Distinguish a valid no-contact result from unavailable TTC evidence. */
export function contactTime(pair) {
  if (!pair || pair.level === 'UNKNOWN') return 'Unavailable';
  return pair.ttc_s == null ? `No contact ≤${pair.horizon_s ?? 3} s` : number(pair.ttc_s, 2, ' s');
}

/** Translate coverage/quality codes without changing the underlying recorded assessment or inventing scene safety. */
export function evidenceReason(reason) {
  const descriptions = { no_supplied_cross_class_pairs_not_evidence_of_safety: 'No worker–hazard pair is available. This does not establish a clear scene.',
    uncalibrated_camera: 'No measured floor calibration for this camera.', unknown_pairs_present: 'One or more pair assessments are unreliable.',
    matching_evidence_unavailable: 'Matching frame evidence is unavailable. Assessment withheld.',
    supplied_objects_only_not_scene_coverage: 'Assessment covers supplied tracks only; scene coverage is unverified.' };
  return descriptions[reason] || reason.replaceAll('_', ' ');
}

/** Restore only a registered source and its own session; discard stale or cross-source saved IDs. */
export function archiveSelection(library, saved) {
  const videoId = library.videos.find(item => item.id === saved?.videoId)?.id || library.videos[0]?.id || null;
  const sessions = library.sessions.filter(item => item.video_id === videoId);
  const sessionId = sessions.find(item => item.id === saved?.sessionId)?.id || sessions[0]?.id || null;
  return { videoId, sessionId };
}

/** Treat incomplete manual entries as absent evidence, never as pixel coordinate zero. */
export function isReferencePoint(point) {
  return Array.isArray(point) && point.length === 2 && point.every(value => typeof value === 'number' && Number.isFinite(value));
}

/** Allow keyboard entry in any corner/axis order while preserving blanks until explicitly entered. */
export function referenceCoordinate(points, index, axis, text) {
  return Array.from({ length: Math.max(points.length, index + 1) }, (_, current) =>
    [0, 1].map(coordinate => current === index && coordinate === axis ? text === '' ? '' : Number(text) : points[current]?.[coordinate] ?? ''));
}
