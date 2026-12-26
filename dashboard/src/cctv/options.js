export const OPTION_FIELDS = [
  ['Prediction horizon (s)', 'horizon_s', 1.5, 5, .5],
  ['Detection confidence', 'confidence', 0, 1, .05],
  ['Tracker low threshold', 'track_low_confidence', 0, 1, .05],
  ['Tracker high threshold', 'track_high_confidence', 0, 1, .05],
  ['New identity threshold', 'track_new_confidence', 0, 1, .05],
  ['Position uncertainty (m)', 'position_uncertainty_m', 0, 1, .05],
  ['Velocity uncertainty (m/s)', 'velocity_uncertainty_m_s', 0, 1.5, .05],
  ['Forklift circular radius (m)', 'forklift_radius_m', .1, 3, .1],
  ['Worker circular radius (m)', 'pedestrian_radius_m', .1, 1, .05],
];

export function validateOptions(options) {
  for (const [label, name, minimum, maximum] of OPTION_FIELDS) {
    const value = options[name];
    if (typeof value !== 'number' || !Number.isFinite(value) || value < minimum || value > maximum) {
      return `${label}: enter a number from ${minimum} to ${maximum} in Settings.`;
    }
  }
  if (!(options.track_low_confidence < options.track_high_confidence && options.track_high_confidence <= options.track_new_confidence)) {
    return 'Use tracker low < high ≤ new identity threshold in Settings.';
  }
  if (![640, 960].includes(options.image_size) || !['bytetrack', 'botsort'].includes(options.tracker)) {
    return 'Choose a supported inference size and tracker in Settings.';
  }
  return '';
}

export function parseZones(draft) {
  const zones = JSON.parse(draft);
  const kinds = ['restricted_machinery', 'overhead_exclusion', 'crossing', 'obstructed_path'];
  const identifiers = new Set();
  if (!Array.isArray(zones) || zones.length > 16) throw new Error('Enter an array of up to 16 measured zones.');
  for (const zone of zones) {
    if (!zone || typeof zone.id !== 'string' || !/^[A-Za-z0-9_-]{1,40}$/.test(zone.id) || identifiers.has(zone.id) ||
        !kinds.includes(zone.kind) || typeof zone.plane_confirmed !== 'boolean' ||
        !Array.isArray(zone.points_m) || zone.points_m.length < 3 || zone.points_m.length > 16 ||
        zone.points_m.some(point => !Array.isArray(point) || point.length !== 2 || point.some(value => typeof value !== 'number' || !Number.isFinite(value) || Math.abs(value) > 10000))) {
      throw new Error('Each zone needs a unique id, supported kind, 3–16 finite metre coordinates and boolean plane_confirmed.');
    }
    identifiers.add(zone.id);
  }
  return zones;
}
