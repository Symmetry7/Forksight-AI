import React, { useEffect, useState } from 'react';
import { useDashboard } from './useDashboard';
import { humanize, sourceKey, sourceLabel } from './presentation';
import { Icon } from './components/Shared';
import { CameraView, FloorMap, MonitorContext, Telemetry } from './components/Monitor';
import { Calibration, EventLog, ObjectTable, Overview, PairDetails } from './components/Evidence';
import { Settings } from './components/Settings';
import { Brand, ThemeToggle } from './Brand';

const SECTIONS = ['overview', 'monitor', 'events', 'calibration', 'settings'];
const TITLES = { overview: 'Session overview', monitor: 'Live monitor', events: 'Experimental events', calibration: 'Camera calibration', settings: 'Session settings' };

/** Select only supported client-side sections; deep links never change the backend session. */
function initialSection() {
  const section = window.location.hash.slice(1);
  return SECTIONS.includes(section) ? section : 'monitor';
}

/** Group the actual source catalog and existing playback API into a compact operational header. */
function Header({ dashboard, navigate, pendingSource }) {
  const { config, setConfig, catalog, state, connected, loaded, busy, start, control } = dashboard;
  const active = ['starting', 'running', 'paused'].includes(state?.status);
  const canContinue = active && !pendingSource;
  const action = canContinue ? state?.status === 'paused' ? 'Resume playback' : 'Pause playback' : 'Start new run';
  const status = busy ? 'Updating' : !loaded ? 'Connecting' : !connected ? 'Disconnected' : state?.status || 'idle';
  const sourceKind = state?.mode === 'simulation' ? 'Simulation' : state?.mode === 'video' ? 'Video detections' : 'No source';
  return <header className="app-header">
    <a className="brand" href="/?workspace=cctv#monitor" aria-label="ForkSight AI CCTV workspace"><Brand /></a>
    <div className="source-control"><label className="sr-only" htmlFor="source-selector">Video source</label><select id="source-selector" value={sourceKey(config)} disabled={!catalog || busy} onChange={event => {
      const value = event.target.value;
      setConfig(value === 'simulation' ? { ...config, mode: 'simulation' } : { ...config, mode: 'video', source_id: value.slice(6) });
    }}><option value="simulation">Warehouse simulation</option><optgroup label="Local video sources">{(catalog?.sources || []).map(source => <option key={source.id} value={`video:${source.id}`}>{source.label}</option>)}</optgroup><option value="video:webcam">Webcam · not previously tested</option></select></div>
    <div className="header-session"><span className={`source-status ${connected ? '' : 'offline'}`} title={state?.provenance || 'No source running'}><i />{pendingSource ? 'Source change pending' : sourceKind}<span className="status-separator">·</span><span className="session-status">{status}</span></span>
      <div className="playback" aria-label="Source playback controls"><button className="icon-button primary" aria-label={action} title={action} disabled={busy || !catalog || !connected} onClick={() => canContinue ? control(state?.status === 'paused' ? 'resume' : 'pause') : start()}><Icon name={canContinue && state?.status !== 'paused' ? 'pause' : 'play'} /></button><button className="icon-button" aria-label="Stop playback" title="Stop playback" disabled={busy || !active} onClick={() => control('stop')}><Icon name="stop" /></button><button className="icon-button" aria-label="Restart run" title="Restart run · clears histories and event log" disabled={busy || !catalog || !connected} onClick={start}><Icon name="restart" /></button></div>
    </div>
    <ThemeToggle /><button className="header-settings text-button" onClick={() => navigate('settings')}><Icon name="settings" /><span>Settings</span></button>
  </header>;
}

/** Keep navigation real, keyboard-accessible and lightweight without adding a routing dependency. */
function Sidebar({ section, navigate }) {
  return <aside className="sidebar"><nav aria-label="Main navigation">{SECTIONS.map(name => <a key={name} href={`#${name}`} aria-current={section === name ? 'page' : undefined} onClick={() => navigate(name)}><Icon name={name} /><span>{name[0].toUpperCase() + name.slice(1)}</span></a>)}</nav><div className="sidebar-foot"><span className="local-dot" />Local CPU session<span>Research prototype</span></div></aside>;
}

/** Compose a reference-led frontend while the original API and CV/mathematical modules remain unchanged. */
export function App() {
  const dashboard = useDashboard();
  const { catalog, state, raw, events, config, setConfig, connected, loaded, busy, error } = dashboard;
  const [section, setSection] = useState(initialSection);
  useEffect(() => {
    const update = () => setSection(initialSection());
    window.addEventListener('hashchange', update);
    return () => window.removeEventListener('hashchange', update);
  }, []);
  /** Navigate within the frontend without opening sources or altering backend evidence. */
  function navigate(next) { setSection(next); window.location.hash = next; }
  const pendingSource = Boolean(raw?.config && sourceKey(raw.config) !== sourceKey(config));
  const loading = !loaded || state?.status === 'starting' || busy;
  const modeCopy = state?.mode === 'simulation' ? 'Experimental simulation — not a safety system' : state?.mode === 'video'
    ? 'Experimental detections — not a safety system' : 'Experimental research — not a safety system';
  return <>
    <a href="#workspace" className="skip-link">Skip to workspace</a>
    <Header dashboard={dashboard} navigate={navigate} pendingSource={pendingSource} />
    <div className="app-shell"><Sidebar section={section} navigate={navigate} />
      <main id="workspace" tabIndex="-1">
        <div className="workspace-heading"><h1>{TITLES[section]}</h1><p>{modeCopy}</p></div>
        {(error || state?.error) && <div className="message error-message" role="alert"><Icon name="info" /><div><strong>Run could not complete</strong><p>{error || state.error} Correct the source or settings, then start a new run.</p></div></div>}
        {!loaded && <div className="message loading-message" role="status">Connecting to the ForkSight AI local API…</div>}
        {loaded && !connected && <div className="message connection-message" role="alert"><Icon name="info" /><div><strong>Disconnected · risk UNKNOWN</strong><p>Reconnect the local API. Previous forecasts are withheld until fresh evidence arrives.</p></div></div>}
        {pendingSource && <div className="message pending-message"><Icon name="info" /><span>Selected source not applied. Start a new run to switch. Current evidence is from <strong>{sourceLabel(raw.config, catalog)}</strong>.</span></div>}
        {section === 'monitor' && <>
          <div className="monitor-workspace"><CameraView state={state} loading={loading} /><FloorMap state={state} /></div>
          <Telemetry state={state} /><MonitorContext state={state} />
          <EventLog events={events} compact onAllEvents={() => navigate('events')} />
          <div className="provenance-note"><strong className="provenance-label">{state?.mode === 'simulation' ? 'Simulated data' : state?.mode === 'video' ? 'Detected data' : 'No observations'}</strong><span>{state?.provenance || 'Select a source and start a run'}</span>{state?.risk.level === 'UNKNOWN' && <span className="unknown-reason">UNKNOWN · {state.risk.reasons.map(humanize).join(' · ')}</span>}</div>
          <details className="inspection-details"><summary>Object observations and pair analysis</summary><ObjectTable state={state} /><PairDetails state={state} /></details>
        </>}
        {section === 'overview' && <Overview state={state} catalog={catalog} />}
        {section === 'events' && <EventLog events={events} />}
        {section === 'calibration' && <Calibration state={state} config={config} setConfig={setConfig} busy={busy} start={dashboard.start} />}
        {section === 'settings' && <Settings config={config} setConfig={setConfig} catalog={catalog} busy={busy} start={async () => { if (await dashboard.start()) navigate('monitor'); }} />}
        <footer className="safety-footer"><span>Experimental prototype · LOW does not mean safe · No physical control</span><button className="text-button" onClick={() => navigate('overview')}>Validation limits<Icon name="arrow" /></button><a className="attribution" href="https://github.com/heydamir/unslop" target="_blank" rel="noreferrer">Design workflow: Unslop / Damir Sokolovsky</a></footer>
      </main>
    </div>
  </>;
}
