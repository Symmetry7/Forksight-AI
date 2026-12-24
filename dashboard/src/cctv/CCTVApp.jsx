import React, { useEffect, useRef, useState } from 'react';
import { Icon, RiskLabel } from '../components/Shared';
import { CalibrationEditor, EventHistory, EvidenceDialog, Inspector, SourceLibrary } from './Investigation';
import { Player } from './Player';
import { bytes, clock, number } from './format';
import { useCCTV } from './useCCTV';
import { Brand, ThemeToggle } from '../Brand';

const DEFAULT_OPTIONS = { model_id: 'v1', confidence: .1, tracker: 'bytetrack', image_size: 640,
  track_low_confidence: .1, track_high_confidence: .25, track_new_confidence: .3,
  position_uncertainty_m: .2, velocity_uncertainty_m_s: .2, forklift_radius_m: 1, pedestrian_radius_m: .35 };
const NAVIGATION = [['monitor', 'Video analysis', 'monitor'], ['library', 'Video library', 'overview'],
  ['incidents', 'Incident history', 'events'], ['analytics', 'Analytics', 'analytics'],
  ['calibration', 'Floor calibration', 'calibration'], ['settings', 'Settings', 'settings']];

/** Select a hash-registered model for future jobs while retaining the current session's original version. */
function ModelSelector({ options, setOptions, library, session }) {
  const models = library?.models || [];
  return <section className="analysis-settings"><div className="section-title"><h2>Model version</h2></div>
    <div className="cctv-settings-grid"><label>Model for new analyses<select aria-label="Model for new analyses" value={options.model_id || 'v1'} onChange={event => setOptions({ ...options, model_id: event.target.value })}>
      {models.length ? models.map(model => <option key={model.id} value={model.id} disabled={!model.available}>{model.name}{model.available ? '' : ' · unavailable'}</option>) : <option value="v1">V1 · Custom YOLO11n</option>}
    </select></label></div>
    <p>Current record: {session?.model_name || 'No analysis selected'} · {session?.inference_backend || (session ? 'CPU · legacy record' : 'CPU')}.</p>
    {session?.model_sha256 && <p>Weight SHA-256: <code style={{ overflowWrap: 'anywhere' }}>{session.model_sha256}</code></p>}
    {options.confidence > options.track_low_confidence && <p role="status">Detector confidence exceeds the tracker’s low threshold. Low-confidence association candidates will be discarded.</p>}
    <p>V1 remains the default. V2 requires verified training and comparative evaluation before it becomes available.</p>
  </section>;
}

/** Configure the existing detector/association and experimental risk bounds without rewriting any CV implementation. */
function AnalysisSettings({ options, setOptions, library }) {
  const fields = [['Detection confidence', 'confidence', 0, 1, .05], ['Tracker low threshold', 'track_low_confidence', 0, 1, .05],
    ['Tracker high threshold', 'track_high_confidence', 0, 1, .05], ['New identity threshold', 'track_new_confidence', 0, 1, .05],
    ['Position uncertainty (m)', 'position_uncertainty_m', 0, 1, .05], ['Velocity uncertainty (m/s)', 'velocity_uncertainty_m_s', 0, 1.5, .05],
    ['Forklift circular radius (m)', 'forklift_radius_m', .1, 3, .1], ['Worker circular radius (m)', 'pedestrian_radius_m', .1, 1, .05]];
  return <section className="analysis-settings"><div className="section-title"><h2>New analysis settings</h2><span>Existing sessions are not changed</span></div><div className="settings-explanation"><p>Custom YOLO11n and class-aware tracking run locally on CPU. Lowering thresholds can increase false positives; it does not establish forklift recall.</p><p>Track low &lt; high ≤ new identity. Bounds above 0.5 m position or 0.75 m/s velocity cause the existing risk engine to abstain. Circular footprints do not accurately model forks, loads or body orientation.</p></div><div className="cctv-settings-grid"><label>Tracker<select value={options.tracker} onChange={event => setOptions({ ...options, tracker: event.target.value })}><option value="bytetrack">ByteTrack</option><option value="botsort">BoT-SORT</option></select></label><label>Inference size<select value={options.image_size} onChange={event => setOptions({ ...options, image_size: Number(event.target.value) })}><option value="640">640 px</option><option value="960">960 px · slower on CPU</option></select></label>{fields.map(([label, name, minimum, maximum, step]) => <label key={name}>{label}<input type="number" min={minimum} max={maximum} step={step} value={options[name]} onChange={event => setOptions({ ...options, [name]: event.target.value === '' ? '' : Number(event.target.value) })} /></label>)}</div><div className="storage-summary"><h3>Local storage budget</h3><p>{bytes(library?.limits.used_bytes)} used / {bytes(library?.limits.max_storage_bytes)} application limit · {bytes(library?.limits.free_bytes)} disk free.</p><p>Per upload: {bytes(library?.limits.max_upload_bytes)}, 10 minutes, 18,000 frames. The archive reserves 2 GiB of free disk space. Deleting an uploaded source is explicit.</p></div></section>;
}

/** Report measured processing/observation counts with scope, not invented detector accuracy or safety probabilities. */
function AnalysisSummary({ session, events }) {
  if (!session) return <div className="workspace-empty"><Icon name="analytics" /><h2>No analysis selected</h2><p>Process an uploaded video to inspect its recorded performance and evidence coverage.</p></div>;
  return <section className="analysis-summary"><div className="section-title"><h2>{session.filename}</h2><span>{session.status} · {session.id.slice(0, 8)}</span></div><dl className="summary-ledger"><div><dt>Analyzed frames</dt><dd>{session.processed_frames} / {session.total_frames}{session.partial ? ' · partial record' : ''}</dd></div><div><dt>Measured throughput</dt><dd>{number(session.throughput_fps, 2, ' FPS')}</dd></div><div><dt>Latest inference latency</dt><dd>{number(session.inference_ms, 2, ' ms')}</dd></div><div><dt>Observed track samples</dt><dd>{session.valid_tracking_observations}</dd></div><div><dt>Reliable motion samples</dt><dd>{session.reliable_motion_observations}</dd></div><div><dt>Recorded transitions</dt><dd>{events.length}</dd></div><div><dt>Recorded HIGH / CAUTION frames</dt><dd>{session.risk_frames.HIGH || 0} / {session.risk_frames.CAUTION || 0}</dd></div><div><dt>UNKNOWN frames</dt><dd>{session.risk_frames.UNKNOWN || 0}</dd></div><div><dt>Calibration</dt><dd>{session.calibration ? `User measured · ${session.calibration.version.slice(0, 8)} · unverified` : 'Absent · metric assessment unavailable'}</dd></div></dl><div className="summary-limitations"><h3>Interpretation limits</h3><p>Track samples are observations, not verified correct identities. These counts do not measure detector recall, IDF1 or collision-detection accuracy. Throughput includes decoding, model startup, tracking and persistence, not just neural inference.</p><p>The earlier diagnostic windows had zero forklift recall and zero forklift IDF1, with shelving false positives. A missing forklift cannot produce a reliable conflict assessment. Uploaded footage has no independently verified provenance or annotations.</p><p>Timebase: {session.metadata.timestamp_basis}. Unverified decoder timing withholds motion and metric risk. Lens distortion and actual floor contacts are not independently verified. No accident probability or deployment-readiness claim is made.</p></div><div className="export-actions"><a href={`/api/cctv/sessions/${session.id}/export/json`} download>Export analysis record<Icon name="download" /></a><a href={`/api/cctv/sessions/${session.id}/export/csv`} download>Export incident CSV<Icon name="download" /></a></div></section>;
}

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
        {section === 'settings' && <><ModelSelector options={options} setOptions={setOptions} library={library} session={session} /><AnalysisSettings options={options} setOptions={setOptions} library={library} /></>}
        {section === 'analytics' && <AnalysisSummary session={session} events={events} />}
        <footer className="cctv-footer"><span>{library?.runtime?.model || 'Custom YOLO11n'}<span className="separate">·</span>{session?.options.tracker === 'botsort' ? 'BoT-SORT' : 'ByteTrack'}<span className="separate">·</span>CPU<span className="separate">·</span>Local processing</span><span>Industrial safety performance is not validated. UNKNOWN is not safe.</span><a href="https://github.com/heydamir/unslop" target="_blank" rel="noreferrer" className="workflow-credit">Design workflow: Unslop</a></footer>
      </main>
    </div><EvidenceDialog event={evidence} close={() => setEvidence(null)} />
  </div>;
}
