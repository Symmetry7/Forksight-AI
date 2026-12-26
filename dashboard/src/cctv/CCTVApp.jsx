import React, { useEffect, useRef, useState } from 'react';
import { Icon, RiskLabel } from '../components/Shared';
import { CalibrationEditor, EventHistory, EvidenceDialog, Inspector, SourceLibrary } from './Investigation';
import { Player } from './Player';
import { bytes, clock, number } from './format';
import { useCCTV } from './useCCTV';
import { Brand, ThemeToggle } from '../Brand';
import { ModelSelector } from './ModelSelector';
import { AnalysisSettings } from './AnalysisSettings';
import { AnalysisSummary } from './AnalysisSummary';
import { IndustrialSettings } from './IndustrialPanel';

const DEFAULT_OPTIONS = { model_id: 'v1', confidence: .1, tracker: 'bytetrack', image_size: 640,
  track_low_confidence: .1, track_high_confidence: .25, track_new_confidence: .3,
  position_uncertainty_m: .2, velocity_uncertainty_m_s: .2, forklift_radius_m: 1, pedestrian_radius_m: .35, horizon_s: 3, zones: [] };
const NAVIGATION = [['monitor', 'Video analysis', 'monitor'], ['library', 'Video library', 'overview'],
  ['incidents', 'Incident history', 'events'], ['analytics', 'Analytics', 'analytics'],
  ['calibration', 'Floor calibration', 'calibration'], ['settings', 'Settings', 'settings']];


/** Compose the real upload→analysis→stored replay→incident investigation workflow around a dominant CCTV feed. */
export function CCTVApp() {
  const archive = useCCTV();
  const { library, video, videoId, sessionId, events, connected, error, setError, upload, busy } = archive;
  const session = archive.session?.id === sessionId && archive.session.video_id === videoId ? archive.session : null;
  const [section, setSection] = useState(() => NAVIGATION.some(([name]) => name === location.hash.slice(1)) ? location.hash.slice(1) : 'monitor');
  const [options, setOptions] = useState(DEFAULT_OPTIONS);
  const [overlays, setOverlays] = useState({ raw: false, ids: true, trails: true, predictions: true, risk: true });
  const [target, setTarget] = useState(1);
  const [frame, setFrame] = useState(null);
  const [unavailableFrame, setUnavailableFrame] = useState(false);
  const [evidence, setEvidence] = useState(null);
  const picker = useRef(null);
  const pendingJump = useRef(null);
  const working = Boolean(session && ['queued', 'processing', 'cancelling'].includes(session.status));
  useEffect(() => {
    const update = () => { const next = location.hash.slice(1); if (NAVIGATION.some(([name]) => name === next)) setSection(next); };
    window.addEventListener('hashchange', update);
    return () => window.removeEventListener('hashchange', update);
  }, []);
  useEffect(() => { setFrame(null); setUnavailableFrame(false); setTarget(pendingJump.current?.session_id === sessionId ? pendingJump.current.frame_number : 1); pendingJump.current = null; }, [sessionId]);
  useEffect(() => { if (session && !working) archive.refresh().catch(failure => setError(failure.message)); }, [session?.status]);
  /** Change only the visible frontend section, never implicitly start inference or camera capture. */
  function navigate(next) { setSection(next); location.hash = next; }
  /** Start analysis only after the explicit workflow button is pressed. */
  async function start(workflow) { if (await archive.start(workflow, options)) navigate('monitor'); }
  /** Jump to the incident's own session and exact capture frame without regenerating its identities. */
  function jump(event) {
    if (event.session_id !== sessionId) pendingJump.current = event;
    archive.setVideoId(event.video_id); archive.setSessionId(event.session_id); setTarget(event.frame_number); navigate('monitor');
  }
  /** Confirm destructive archive cleanup and leave original source files outside this application's storage untouched. */
  async function removeVideo(source) {
    if (!window.confirm(`Delete the uploaded copy of “${source.name}” and all its analysis/evidence? The original file is not changed.`)) return;
    if (await archive.mutate(`/api/cctv/videos/${source.id}`, null, 'DELETE')) {
      if (videoId === source.id) { archive.setVideoId(null); archive.setSessionId(null); }
    }
  }
  const presentedFrame = frame && frame.session_id === sessionId ? unavailableFrame || !connected ? { ...frame,
    objects: frame.objects.map(object => ({ ...object, reliable: false, speed_m_s: null, velocity_m_s: null, predictions: [] })),
    risk: { level: 'UNKNOWN', reasons: ['matching_evidence_unavailable'], pairs: [] } } : frame : null;
  return <div className="cctv-app">
    <a className="skip-link" href="#cctv-workspace">Skip to video workspace</a>
    <header className="cctv-header"><a href="#monitor" className="cctv-brand" aria-label="ForkSight AI video analysis" onClick={() => navigate('monitor')}><Brand /></a>
      <nav className="cctv-navigation" aria-label="CCTV navigation">{NAVIGATION.map(([name, label, icon]) => <a key={name} href={`#${name}`} aria-label={label} title={label} aria-current={section === name ? 'page' : undefined} onClick={() => navigate(name)}><Icon name={icon} /><span>{label}</span></a>)}<a href="/?workspace=simulation#monitor" aria-label="Simulation lab" title="Separate simulation lab"><Icon name="simulation" /><span>Simulation lab</span></a></nav>
      <div className="header-actions"><div className={`analysis-status ${connected ? '' : 'disconnected'}`} role="status"><i />{!library ? 'Connecting' : !connected ? 'Disconnected · UNKNOWN' : upload ? upload.validating ? 'Validating video' : 'Uploading' : working ? `Processing ${Math.round(session.progress * 100)}%` : session ? session.status : 'Ready for footage'}</div><ThemeToggle /><button className="header-utility" onClick={() => navigate('settings')} aria-label="Open analysis settings"><Icon name="settings" /></button></div></header>
    <div className="cctv-shell">
      <main id="cctv-workspace" tabIndex="-1">
        <div className="cctv-toolbar"><button className="cctv-primary upload-trigger" disabled={Boolean(upload) || busy} onClick={() => picker.current.click()}><Icon name="upload" />Upload CCTV</button><input ref={picker} className="sr-only" tabIndex="-1" aria-label="Upload CCTV file" type="file" accept=".mp4,.avi,.mov,.mkv,.webm,.m4v,.mpeg,.mpg" onChange={event => { archive.uploadFile(event.target.files[0]); event.target.value = ''; }} />
          <label className="source-picker"><span className="sr-only">Selected CCTV video</span><select aria-label="Selected CCTV video" value={videoId || ''} disabled={!library?.videos.length || Boolean(upload)} onChange={event => archive.selectVideo(event.target.value)}><option value="" disabled>Select uploaded footage</option>{library?.videos.map(source => <option key={source.id} value={source.id}>{source.name}</option>)}</select></label>
          <div className="workflow-controls"><button disabled={!video || working || busy || Boolean(upload) || !connected} onClick={() => start('progressive')} title="Progressive analysis of recorded footage; not a live camera"><Icon name="monitor" />Live Preview</button><button className="process-trigger" disabled={!video || working || busy || Boolean(upload) || !connected} onClick={() => start('process_first')}><Icon name="play" />Process &amp; Review</button><button aria-label="Cancel analysis" disabled={!working || busy} onClick={() => archive.mutate(`/api/cctv/sessions/${session.id}/cancel`)}><Icon name="stop" /><span>Stop</span></button></div><button className="calibration-trigger" onClick={() => navigate('calibration')} disabled={!video}><Icon name="calibration" /><span>Calibration</span></button></div>
        {upload && <div className="upload-progress" role="status"><span>{upload.validating ? 'Upload received · checking every decoded frame…' : `Uploading ${upload.name} · ${Math.round(upload.progress * 100)}%`}</span><progress max="1" value={upload.progress} aria-label="Upload progress" /><button onClick={archive.cancelUpload}>Cancel upload</button></div>}
        {error && <div className="cctv-error" role="alert"><Icon name="info" /><span>{error}</span><button onClick={() => { setError(''); archive.refresh().catch(failure => setError(failure.message)); }} aria-label="Dismiss message and retry connection">Dismiss / retry</button></div>}
        {session?.error && <div className="cctv-error" role="alert"><Icon name="info" /><span>{session.error} Completed frames remain a partial record; no missing results are fabricated.</span></div>}
        {!library && !error && <p className="cctv-loading" role="status"><img src="/assets/brand/symbols/ForkSight-AI-Symbol-Orange.svg" alt="" />Loading the ForkSight AI video archive…</p>}
        {section === 'monitor' && <>
          <div className="analysis-heading"><div><h1>Video analysis</h1><span className="source-type">Recorded video</span></div><div className="analysis-run-picker"><label htmlFor="analysis-session">Analysis</label><select id="analysis-session" value={sessionId || ''} disabled={!library?.sessions.some(item => item.video_id === videoId)} onChange={event => archive.setSessionId(event.target.value)}><option value="">No analysis selected</option>{library?.sessions.filter(item => item.video_id === videoId).map(item => <option value={item.id} key={item.id}>{new Date(item.created_utc).toLocaleTimeString()} · {item.id.slice(0, 8)} · {item.id === session?.id ? session.status : item.status}</option>)}</select></div></div>
          <div className="cctv-monitor-layout"><div className="camera-column"><Player session={session} video={video} target={target} setTarget={setTarget} events={events} overlays={overlays} connected={connected} onFrame={setFrame} onUnavailable={setUnavailableFrame} onError={setError} uploadFile={archive.uploadFile} uploading={Boolean(upload)} />
            <div className="overlay-toolbar" aria-label="Video overlay controls"><span>Overlays</span>{[['raw', 'Raw detections'], ['ids', 'Tracking IDs'], ['trails', 'Trails'], ['predictions', 'Predictions'], ['risk', 'Risk']].map(([key, label]) => <label key={key}><input type="checkbox" checked={overlays[key]} onChange={event => setOverlays({ ...overlays, [key]: event.target.checked })} />{label}</label>)}</div>
            <div className="source-metadata">{video ? <><span>{video.metadata.resolution.join(' × ')}<span className="separate">·</span>{number(video.metadata.fps, 2, ' source FPS')}<span className="separate">·</span>{clock(video.metadata.duration_s)}<span className="separate">·</span>{bytes(video.metadata.size_bytes)}</span><span>{session?.calibration ? 'User-measured floor · unverified' : 'Uncalibrated · metric estimates unavailable'}</span></> : <span>No footage selected. Simulation is available separately in Simulation lab.</span>}</div>
          </div><Inspector key={sessionId || videoId || 'empty'} frame={presentedFrame} video={video} events={events} onIncident={jump} unavailable={unavailableFrame || !connected} /></div>
        </>}
        {section === 'library' && <SourceLibrary library={library} selectVideo={identifier => { archive.selectVideo(identifier); navigate('monitor'); }} removeVideo={removeVideo} busy={busy || working} />}
        {section === 'incidents' && <EventHistory events={events} session={session} onIncident={jump} showEvidence={setEvidence} onError={setError} />}
        {section === 'calibration' && <CalibrationEditor video={video} mutate={archive.mutate} onError={setError} />}
        {section === 'settings' && <><ModelSelector options={options} setOptions={setOptions} library={library} session={session} /><AnalysisSettings options={options} setOptions={setOptions} library={library} /><IndustrialSettings options={options} setOptions={setOptions} /></>}
        {section === 'analytics' && <AnalysisSummary session={session} events={events} />}
        <footer className="cctv-footer"><span>{library?.runtime?.model || 'Custom YOLO11n'}<span className="separate">·</span>{session?.options.tracker === 'botsort' ? 'BoT-SORT' : 'ByteTrack'}<span className="separate">·</span>CPU<span className="separate">·</span>Local processing</span><span>Industrial safety performance is not validated. UNKNOWN is not safe.</span><a href="https://github.com/heydamir/unslop" target="_blank" rel="noreferrer" className="workflow-credit">Design workflow: Unslop</a></footer>
      </main>
    </div><EvidenceDialog event={evidence} close={() => setEvidence(null)} />
  </div>;
}
