import React, { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { Icon } from '../components/Shared';
import { clock, detail, number } from './format';

/** Draw one exact stored image and its same-frame detection, track, forecast and conflict evidence. */
export function paintFrame(canvas, bitmap, frame, resolution, overlays, valid = true) {
  const [width, height] = resolution;
  if (canvas.width !== width) canvas.width = width;
  if (canvas.height !== height) canvas.height = height;
  const context = canvas.getContext('2d');
  context.drawImage(bitmap, 0, 0, width, height);
  if (!frame) return;
  const scale = Math.max(1, width / 960);
  context.lineWidth = scale;
  context.font = `${Math.round(12 * scale)}px Inter, sans-serif`;
  if (overlays.raw) {
    context.strokeStyle = '#d4d4d8'; context.setLineDash([4 * scale, 3 * scale]);
    for (const detection of frame.detections) { const [left, top, right, bottom] = detection.box; context.strokeRect(left, top, right - left, bottom - top); }
    context.setLineDash([]);
  }
  for (const object of frame.objects) {
    if (!object.observed || !object.box) continue;
    const pairs = valid ? frame.risk.pairs.filter(pair => pair.pedestrian_id === object.id || (pair.hazard_id || pair.forklift_id) === object.id) : [];
    const levels = pairs.map(pair => pair.level);
    const riskLevel = levels.includes('HIGH') ? 'HIGH' : !levels.length || levels.includes('UNKNOWN') ? 'UNKNOWN' : levels.includes('CAUTION') ? 'CAUTION' : 'LOW';
    const color = { HIGH: '#ef6b65', CAUTION: '#f4c35b', LOW: '#71c995', UNKNOWN: '#b7bec8' }[riskLevel];
    context.strokeStyle = color; context.fillStyle = color;
    const [left, top, right, bottom] = object.box;
    context.strokeRect(left, top, right - left, bottom - top);
    const label = `${overlays.ids ? object.id : object.label.replaceAll('_', ' ')}  ${number(object.confidence, 2)}`;
    const labelTop = Math.max(16 * scale, top - 6 * scale);
    context.fillStyle = '#111315e8'; context.fillRect(left, labelTop - 14 * scale, context.measureText(label).width + 8 * scale, 19 * scale);
    context.fillStyle = color; context.fillText(label, left + 4 * scale, labelTop);
    if (overlays.trails) {
      context.beginPath();
      object.trail_px.forEach((point, index, points) => {
        if (index && point.frame_number === points[index - 1].frame_number + 1) context.lineTo(...point.pixel);
        else context.moveTo(...point.pixel);
      });
      context.stroke();
    }
    if (valid && overlays.predictions && object.reliable && object.prediction_pixels.length) {
      context.setLineDash([7 * scale, 5 * scale]); context.beginPath(); context.moveTo(...object.contact_px);
      object.prediction_pixels.forEach(point => context.lineTo(...point.pixel)); context.stroke(); context.setLineDash([]);
      for (const prediction of object.prediction_pixels) {
        context.beginPath(); context.arc(...prediction.pixel, 3 * scale, 0, Math.PI * 2); context.stroke();
        context.fillText(`+${prediction.horizon_s}s`, prediction.pixel[0] + 5 * scale, prediction.pixel[1] - 4 * scale);
      }
    }
  }
  if (valid && overlays.risk) {
    for (const pair of frame.risk.pairs) {
      if (!pair.conflict_pixel || !['HIGH', 'CAUTION'].includes(pair.level)) continue;
      const [horizontal, vertical] = pair.conflict_pixel;
      context.strokeStyle = pair.level === 'HIGH' ? '#fb8585' : '#f4c35b'; context.lineWidth = 2 * scale;
      context.beginPath(); context.arc(horizontal, vertical, 12 * scale, 0, Math.PI * 2);
      context.moveTo(horizontal - 6 * scale, vertical - 6 * scale); context.lineTo(horizontal + 6 * scale, vertical + 6 * scale);
      context.moveTo(horizontal + 6 * scale, vertical - 6 * scale); context.lineTo(horizontal - 6 * scale, vertical + 6 * scale); context.stroke();
    }
  }
}

/** Replay committed JPEG/result pairs; scrubbing and speed controls never call the detector or tracker. */
export function Player({ session, video, target, setTarget, events, overlays, connected, onFrame, onUnavailable, onError, uploadFile, uploading }) {
  const canvas = useRef(null);
  const shell = useRef(null);
  const cached = useRef(null);
  const playbackAnchor = useRef(null);
  const frameEpoch = useRef(0);
  const onFrameRef = useRef(onFrame);
  const onUnavailableRef = useRef(onUnavailable);
  const onErrorRef = useRef(onError);
  onFrameRef.current = onFrame; onUnavailableRef.current = onUnavailable; onErrorRef.current = onError;
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [pending, setPending] = useState(false);
  const [buffering, setBuffering] = useState(false);
  const [loadError, setLoadError] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const [displayed, setDisplayed] = useState(null);
  const [following, setFollowing] = useState(true);
  const [timestamps, setTimestamps] = useState([]);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const running = session && ['queued', 'processing', 'cancelling'].includes(session.status);
  const reviewable = Boolean(session?.processed_frames && (session.options.workflow === 'progressive' || !running));
  const maximum = reviewable ? session.processed_frames : 0;
  const resolution = video?.metadata.resolution || [1280, 720];

  useEffect(() => {
    const change = () => setIsFullscreen(document.fullscreenElement === shell.current);
    const escape = event => {
      if (event.key === 'Escape' && document.fullscreenElement === shell.current) document.exitFullscreen().catch(() => {});
    };
    document.addEventListener('fullscreenchange', change);
    document.addEventListener('keydown', escape);
    return () => { document.removeEventListener('fullscreenchange', change); document.removeEventListener('keydown', escape); };
  }, []);

  useEffect(() => {
    if (!session?.id || !maximum || running && following) return undefined;
    let disposed = false;
    fetch(`/api/cctv/sessions/${session.id}/timeline`).then(response => {
      if (!response.ok) throw new Error('Stored playback timestamps are unavailable.');
      return response.json();
    }).then(result => { if (!disposed) setTimestamps(result); }).catch(failure => { if (!disposed) onErrorRef.current(failure.message); });
    return () => { disposed = true; };
  }, [session?.id, maximum, running, following]);

  useEffect(() => {
    frameEpoch.current += 1;
    setPlaying(false); setFollowing(true); setDisplayed(null); setTimestamps([]); setLoadError(false);
    onFrameRef.current(null); onUnavailableRef.current(true);
    cached.current?.bitmap.close(); cached.current = null;
    if (canvas.current) { canvas.current.getContext('2d').clearRect(0, 0, canvas.current.width, canvas.current.height); delete canvas.current.dataset.frameNumber; }
  }, [session?.id]);

  useEffect(() => {
    if (!pending) { setBuffering(false); return undefined; }
    const timer = setTimeout(() => setBuffering(true), 200);
    return () => clearTimeout(timer);
  }, [pending]);

  useEffect(() => {
    if (running && reviewable && following) setTarget(maximum);
    else if (maximum && (target < 1 || target > maximum)) setTarget(1);
  }, [maximum, running, following, reviewable, target, setTarget]);

  useEffect(() => {
    if (!session?.id || !maximum || target < 1 || target > maximum) return undefined;
    if (cached.current?.data.session_id === session.id && cached.current.data.frame_number === target) {
      setPending(false); setLoadError(false); onUnavailableRef.current(false); setDisplayed(cached.current.data); onFrameRef.current(cached.current.data);
      return undefined;
    }
    let cancelled = false;
    const revision = frameEpoch.current;
    const controller = new AbortController();
    setPending(true);
    /** Commit image and evidence only after both have arrived for the same requested frame. */
    async function load() {
      try {
        const [dataResponse, imageResponse] = await Promise.all([
          fetch(`/api/cctv/sessions/${session.id}/frames/${target}`, { signal: controller.signal }),
          fetch(`/api/cctv/sessions/${session.id}/frames/${target}.jpg`, { signal: controller.signal }),
        ]);
        if (!dataResponse.ok) throw new Error(detail((await dataResponse.json()).detail));
        if (!imageResponse.ok) throw new Error('The stored image is unavailable. Do not interpret its measurements without matching visual evidence.');
        const [data, blob] = await Promise.all([dataResponse.json(), imageResponse.blob()]);
        if (data.session_id !== session.id || data.frame_number !== target) throw new Error('Frame identity mismatch. Evidence withheld.');
        const bitmap = await createImageBitmap(blob);
        if (cancelled || revision !== frameEpoch.current) { bitmap.close(); return; }
        cached.current?.bitmap.close(); cached.current = { bitmap, data };
        setDisplayed(data); setPending(false); setLoadError(false); onUnavailableRef.current(false); onFrameRef.current(data);
      } catch (failure) {
        if (!cancelled && failure.name !== 'AbortError') { setPlaying(false); setPending(false); setLoadError(true); onUnavailableRef.current(true); onErrorRef.current(failure.message); }
      }
    }
    load();
    return () => { cancelled = true; controller.abort(); };
  }, [session?.id, target, maximum > 0, attempt]);

  useEffect(() => { playbackAnchor.current = playing && displayed ? { time: performance.now(), frame: displayed.frame_number, capture: displayed.timestamp_s } : null; }, [playing, speed, session?.id]);

  useLayoutEffect(() => {
    if (cached.current && canvas.current && cached.current.data === displayed) {
      paintFrame(canvas.current, cached.current.bitmap, displayed, resolution, overlays, connected && !loadError);
      canvas.current.dataset.frameNumber = String(displayed.frame_number);
    }
  }, [displayed, overlays, connected, loadError, resolution[0], resolution[1]]);

  useEffect(() => {
    if (!playing || pending || !displayed || !maximum) return undefined;
    if (displayed.frame_number >= maximum) { setPlaying(false); return undefined; }
    const anchor = playbackAnchor.current || { time: performance.now(), frame: displayed.frame_number, capture: displayed.timestamp_s };
    const rate = session.metadata.fps * speed;
    const nextCapture = timestamps[displayed.frame_number];
    const due = nextCapture == null ? anchor.time + (displayed.frame_number + 1 - anchor.frame) * 1000 / rate
      : anchor.time + (nextCapture - anchor.capture) * 1000 / speed;
    const timer = setTimeout(() => {
      let next = anchor.frame + Math.floor((performance.now() - anchor.time) * rate / 1000);
      if (timestamps.length) {
        const wanted = anchor.capture + (performance.now() - anchor.time) * speed / 1000;
        let lower = 0, upper = timestamps.length;
        while (lower < upper) { const middle = Math.floor((lower + upper) / 2); if (timestamps[middle] <= wanted) lower = middle + 1; else upper = middle; }
        next = lower;
      }
      setTarget(Math.min(maximum, Math.max(displayed.frame_number + 1, next)));
    }, Math.max(0, due - performance.now()));
    return () => clearTimeout(timer);
  }, [playing, pending, displayed, maximum, session?.metadata.fps, speed, setTarget, timestamps]);

  useEffect(() => () => cached.current?.bitmap.close(), []);

  /** Navigate only committed frames, disabling progressive follow mode for deliberate investigation. */
  function seek(number) { setPlaying(false); setFollowing(false); setTarget(Math.max(1, Math.min(maximum, number))); }
  /** Freeze the last committed frame synchronously, invalidating any in-flight replay response. */
  function togglePlayback() {
    setFollowing(false);
    if (playing) {
      frameEpoch.current += 1;
      setPlaying(false); setPending(false);
      if (cached.current) setTarget(cached.current.data.frame_number);
    } else {
      if (displayed?.frame_number >= maximum) setTarget(1);
      setPlaying(true);
    }
  }
  /** Ask the browser to fullscreen the actual player and retain normal controls on rejection. */
  async function fullscreen() {
    try { if (document.fullscreenElement) await document.exitFullscreen(); else await shell.current.requestFullscreen(); }
    catch { onError('Fullscreen was blocked by the browser. Continue in the normal player.'); }
  }
  const stageLabel = uploading ? 'Uploading and validating footage' : running && !reviewable ? 'Analyzing before playback' : video ? 'Video ready for analysis' : 'Upload CCTV footage';
  return <section className="cctv-player" ref={shell} aria-label="Recorded video player">
    <div className="feed-heading"><span><i className="source-square" />{video?.name || 'Recorded footage'}</span><span>{session ? 'Stored analysis' : 'Source preview'}{video && ` · ${resolution.join(' × ')}`}</span></div>
    <div className={`cctv-stage ${video ? '' : 'drop-stage'}`} onDragOver={event => event.preventDefault()} onDrop={event => {
      event.preventDefault(); if (event.dataTransfer.files.length === 1) uploadFile(event.dataTransfer.files[0]); else onError('Drop one video at a time.');
    }}>
      {reviewable ? <canvas ref={canvas} aria-label="Recorded video with matching stored detections and tracking" /> : video && !running ? <img className="source-poster" src={video.poster_url} alt="First decoded source frame, before analysis" /> : <div className="feed-empty"><Icon name={running ? 'monitor' : 'upload'} /><h2>{stageLabel}</h2><p>{running ? `${session.processed_frames} of ${session.total_frames} frames processed. Playback opens when processing finishes.` : 'Drop a video here or choose Upload CCTV. Files stay on this computer.'}</p>{!video && <span>MP4, AVI, MOV, MKV, WebM · up to 256 MiB</span>}</div>}
      <span className="feed-source-label">Recorded video{running && session.options.workflow === 'progressive' ? ' · progressive analysis, not live CCTV' : ''}</span>
      {pending && (buffering || !displayed) && <span className="frame-loading" role="status">Loading frame {target}…</span>}
      {loadError && !pending && <button className="frame-loading" onClick={() => setAttempt(value => value + 1)}>Frame unavailable · retry</button>}
      {!connected && <span className="frame-loading warning">Disconnected · historical image · risk UNKNOWN</span>}
      {running && reviewable && <button className="follow-toggle" onClick={() => { setFollowing(!following); setPlaying(false); }}>{following ? 'Following analysis' : 'Follow latest analyzed frame'}</button>}
    </div>
    <div className="player-timeline"><input aria-label="Video timeline" type="range" min="1" max={Math.max(1, maximum)} value={Math.max(1, Math.min(target, maximum || 1))} disabled={!maximum} onChange={event => seek(Number(event.target.value))} />
      <div className="incident-markers" aria-label="Incident markers">{events.filter(event => event.frame_number <= maximum).map(event => <button key={event.id} className={`marker marker-${event.risk_level.toLowerCase()}`} style={{ left: `${(event.frame_number - 1) / Math.max(1, maximum - 1) * 100}%` }} onClick={() => seek(event.frame_number)} aria-label={`Jump to ${event.classification} at ${clock(event.timestamp_s)}`} title={`${clock(event.timestamp_s)} · ${event.risk_level}`} />)}</div>
    </div>
    <div className="player-controls"><div className="transport">
      <button aria-label={playing ? 'Pause video' : 'Play video'} disabled={!maximum || !playing && pending || running && following} onClick={togglePlayback}><Icon name={playing ? 'pause' : 'play'} /></button>
      <button aria-label="Previous frame" disabled={!maximum || (displayed?.frame_number || 1) <= 1} onClick={() => seek((displayed?.frame_number || 1) - 1)}><Icon name="stepBack" /></button><button aria-label="Next frame" disabled={!maximum || (displayed?.frame_number || 1) >= maximum} onClick={() => seek((displayed?.frame_number || 1) + 1)}><Icon name="stepForward" /></button>
      <button aria-label="Restart playback" disabled={!maximum} onClick={() => seek(1)}><Icon name="restart" /></button>
    </div><span className="timecode">{clock(displayed?.timestamp_s ?? 0)} <span>/ {clock(video?.metadata.duration_s)}</span><small>Frame {displayed?.frame_number || '—'} / {video?.metadata.frame_count || '—'}</small></span>
      <label className="playback-speed"><span className="sr-only">Playback speed</span><select aria-label="Playback speed" value={speed} onChange={event => setSpeed(Number(event.target.value))}>{[.25, .5, 1, 1.5, 2].map(value => <option key={value} value={value}>{value}×</option>)}</select></label><button aria-label={isFullscreen ? 'Exit fullscreen' : 'Fullscreen video'} disabled={!video} onClick={fullscreen}><Icon name="fullscreen" /></button>
    </div>
    <div className="processing-line"><span>{session ? `${session.status === 'completed' ? 'Analysis complete' : session.status} · ${session.processed_frames} / ${session.total_frames} frames${session.partial && !running ? ' · PARTIAL RECORD' : ''}` : 'No analysis started'}</span><span>{number(session?.throughput_fps, 1, ' processing FPS')}<span className="separate">·</span>{number(session?.inference_ms, 1, ' ms inference')}{running && ` · ETA ${number(session.eta_s, 0, ' s')}`}</span></div>
    {running && <progress aria-label="Analysis progress" max="1" value={session.progress} />}
  </section>;
}
