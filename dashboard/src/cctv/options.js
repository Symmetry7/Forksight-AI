export const OPTION_FIELDS = [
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
