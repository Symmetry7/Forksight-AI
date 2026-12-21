import { useEffect, useRef, useState } from 'react';
import { presentState } from './presentation';

export const INITIAL_CONFIG = {
  mode: 'simulation', scenario: 'crossing', source_id: 'warehouse_camera_0', camera_index: 0,
  tracker: 'bytetrack', confidence: 0.1, image_size: 640, seed: 42, camera_angle: 40,
  noise_px: 0, calibration_enabled: true, position_uncertainty_m: 0.1,
  velocity_uncertainty_m_s: 0.1, forklift_radius_m: 1, pedestrian_radius_m: 0.35,
  high_ttc_s: 1.5, caution_clearance_m: 0.5,
};

/** Own the existing API polling/control workflow independently of layout, preserving fail-closed snapshots. */
export function useDashboard() {
  const [catalog, setCatalog] = useState(null);
  const [raw, setRaw] = useState(null);
  const [events, setEvents] = useState([]);
  const [config, setConfig] = useState(INITIAL_CONFIG);
  const [connected, setConnected] = useState(false);
  const [received, setReceived] = useState(0);
  const [now, setNow] = useState(Date.now());
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const [loaded, setLoaded] = useState(false);
  const generation = useRef(0);
  const pending = useRef(false);
  const hydrated = useRef(false);

  useEffect(() => {
    let cancelled = false;
    let timer;
    let controller;
    /** Poll snapshots without advancing inference or accepting obsolete responses after a command. */
    async function poll() {
      const revision = generation.current;
      controller = new AbortController();
      const timeout = setTimeout(() => controller.abort(), 1500);
      try {
        const paths = catalog ? ['/api/state', '/api/events'] : ['/api/state', '/api/events', '/api/catalog'];
        const results = await Promise.all(paths.map(async path => {
          const response = await fetch(path, { signal: controller.signal });
          if (!response.ok) throw new Error(`Dashboard API returned ${response.status}`);
          return response.json();
        }));
        if (!cancelled && !pending.current && revision === generation.current) {
          setRaw(results[0]);
          setEvents(results[1]);
          if (results[2]) setCatalog(results[2]);
          if (!hydrated.current) {
            hydrated.current = true;
            const choices = results[2]?.sources || [];
            const initial = results[0].config || INITIAL_CONFIG;
            setConfig({ ...initial, source_id: initial.source_id === 'webcam' || choices.some(source => source.id === initial.source_id)
              ? initial.source_id : choices[0]?.id || 'webcam' });
          }
          setReceived(Date.now()); setConnected(true); setLoaded(true);
        }
      } catch {
        if (!cancelled) { setConnected(false); setLoaded(true); }
      } finally {
        clearTimeout(timeout);
        if (!cancelled) timer = setTimeout(poll, 250);
      }
    }
    poll();
    return () => { cancelled = true; clearTimeout(timer); controller?.abort(); };
  }, [Boolean(catalog)]);

  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 250);
    return () => clearInterval(timer);
  }, []);

  /** Submit only the existing typed API operations and withhold current risk until acknowledged evidence returns. */
  async function command(path, body) {
    if (pending.current) return false;
    generation.current += 1;
    pending.current = true;
    setBusy(true); setError('');
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 8000);
    try {
      const response = await fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body), signal: controller.signal });
      const result = await response.json();
      if (!response.ok) throw new Error(typeof result.detail === 'string' ? result.detail : 'Settings rejected. Check the allowed ranges.');
      setRaw(result); setReceived(Date.now()); setConnected(true);
      if (path === '/api/session') setEvents([]);
      return true;
    } catch (failure) {
      setError(failure.name === 'AbortError' ? 'Request timed out. Check the server before starting another run.' : failure.message);
      setConnected(false);
      return false;
    } finally {
      clearTimeout(timeout); pending.current = false; generation.current += 1; setBusy(false);
    }
  }

  const state = presentState(busy && raw ? { ...raw, status: 'starting' } : raw, connected, received, now);
  return { catalog, state, raw, events, config, setConfig, connected, loaded, error, busy,
    start: () => command('/api/session', config), control: action => command('/api/control', { action }) };
}
