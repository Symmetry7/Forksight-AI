import React from 'react';

/** Render a consistent 20px line-icon vocabulary with accessible names supplied by the surrounding control. */
export function Icon({ name, className = '' }) {
  const paths = {
    sun: 'M12 3v2m0 14v2M3 12h2m14 0h2M5.6 5.6 7 7m10 10 1.4 1.4M5.6 18.4 7 17M17 7l1.4-1.4M16 12a4 4 0 1 1-8 0 4 4 0 0 1 8 0Z',
    moon: 'M20 13.4A8.4 8.4 0 0 1 10.6 4 8.5 8.5 0 1 0 20 13.4Z',
    overview: 'M4 7h16v14H4ZM7 7V3h10v4', monitor: 'M3 5h13v14H3Zm13 5 5-3v10l-5-3',
    events: 'M6 9a6 6 0 0 1 12 0v6l2 3H4l2-3ZM10 21h4',
    calibration: 'M12 2v4m0 12v4M2 12h4m12 0h4M18 12a6 6 0 1 1-12 0 6 6 0 0 1 12 0Z',
    settings: 'm9 3-1 3-3 1-2 3 2 2v3l3 1 1 3h4l1-3 3-1v-3l2-2-2-3-3-1-1-3ZM15 11a3 3 0 1 1-6 0 3 3 0 0 1 6 0Z',
    play: 'm8 5 11 7-11 7Z', pause: 'M8 5v14M16 5v14', stop: 'M5 5h14v14H5Z',
    restart: 'M4 10a8 8 0 1 1 0 5M4 4v6h6', download: 'M12 3v12m-5-5 5 5 5-5M4 17v4h16v-4',
    arrow: 'M5 12h14m-5-5 5 5-5 5', search: 'M16 16l5 5M18 10a8 8 0 1 1-16 0 8 8 0 0 1 16 0Z',
    info: 'M12 11v6m0-10h.01M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0Z',
    upload: 'M12 16V3m-5 5 5-5 5 5M4 16v5h16v-5', fullscreen: 'M8 3H3v5m13-5h5v5M3 16v5h5m8 0h5v-5',
    stepBack: 'M5 5v14m14-14L9 12l10 7Z', stepForward: 'M19 5v14M5 5l10 7-10 7Z',
    analytics: 'M4 20h17M7 16v-5m5 5V5m5 11V8', simulation: 'm12 3 9 5v9l-9 5-9-5V8Zm-9 5 9 5 9-5m-9 5v9',
    lock: 'M6 10h12v11H6Zm3 0V6a3 3 0 0 1 6 0v4',
  };
  return <svg className={className} width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor"
    strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d={paths[name] || paths.info} /></svg>;
}

/** Pair every semantic risk color with a written level; UNKNOWN stays neutral, never safe green. */
export function RiskLabel({ level = 'UNKNOWN' }) {
  return <span className={`risk-label risk-${level.toLowerCase()}`}>{level}</span>;
}

/** Keep inputs native, labelled, bounded and required; settings are submitted through the existing API. */
export function NumberField({ label, name, config, setConfig, min, max, step = 0.1 }) {
  return <label className="field"><span>{label}</span><input type="number" min={min} max={max} step={step} required
    value={config[name]} onChange={event => setConfig({ ...config, [name]: event.target.value === '' ? '' : Number(event.target.value) })} /></label>;
}

/** Use a compact framed section rather than decorative nested summary cards. */
export function PanelHeading({ title, children }) {
  return <div className="panel-heading"><h2>{title}</h2>{children}</div>;
}
