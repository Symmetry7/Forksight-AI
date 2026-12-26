import { useCallback, useEffect, useRef, useState } from 'react';
import { archiveSelection, bytes, detail } from './format';
import { pollInterval, retainEqual, shouldRefreshEvents } from '../polling';
import { validateOptions } from './options';

/** Send same-origin archive requests and preserve the server's actual validation/error message. */
export async function request(path, options) {
  const response = await fetch(path, options);
  const result = await response.json();
  if (!response.ok) throw new Error(detail(result.detail));
  return result;
}

/** Manage persistent sources and analysis jobs independently of playback and presentation. */
export function useCCTV() {
  const [library, setLibrary] = useState(null);
  const [videoId, setVideoId] = useState(null);
  const [sessionId, setSessionId] = useState(null);
  const [session, setSession] = useState(null);
  const [events, setEvents] = useState([]);
  const [error, setError] = useState('');
  const [connected, setConnected] = useState(true);
  const [upload, setUpload] = useState(null);
  const [busy, setBusy] = useState(false);
  const uploadRequest = useRef(null);
  const hydrated = useRef(false);
  const operation = useRef(false);

  /** Refresh source metadata without replacing an investigator's current source/session selection. */
  const refresh = useCallback(async () => {
    const data = await request('/api/cctv/library');
    setLibrary(previous => retainEqual(previous, data));
    if (!hydrated.current) {
      let saved;
      try { saved = JSON.parse(localStorage.getItem('factoryshield.cctv.selection')); } catch { saved = null; }
      const selected = archiveSelection(data, saved);
      hydrated.current = true;
      setVideoId(selected.videoId);
      setSessionId(selected.sessionId);
    }
    return data;
  }, []);

  useEffect(() => {
    if (!hydrated.current) return;
    try { localStorage.setItem('factoryshield.cctv.selection', JSON.stringify({ videoId, sessionId })); } catch {}
  }, [videoId, sessionId]);

  useEffect(() => {
    let disposed = false;
    let timer;
    let controller;
    let previousSession;
    /** Poll only the selected session and its events; never launch analysis or reuse another session's response. */
    async function poll() {
      let status;
      controller = new AbortController();
      const timeout = setTimeout(() => controller.abort(), 5000);
      try {
        const current = sessionId ? await request(`/api/cctv/sessions/${sessionId}`, { signal: controller.signal }) : null;
        const incidents = shouldRefreshEvents(previousSession, current)
          ? await request(`/api/cctv/incidents?session_id=${sessionId}`, { signal: controller.signal }) : null;
        const metadata = !sessionId ? await request('/api/cctv/library', { signal: controller.signal }) : null;
        previousSession = current;
        status = current?.status;
        if (!disposed) {
          setSession(previous => retainEqual(previous, current));
          if (incidents) setEvents(previous => retainEqual(previous, incidents));
          if (metadata) setLibrary(previous => retainEqual(previous, metadata));
          setConnected(true);
        }
      } catch (failure) {
        if (!disposed) { setConnected(false); setError(failure.message); }
      } finally {
        clearTimeout(timeout);
        if (!disposed) timer = setTimeout(poll, pollInterval(status));
      }
    }
    setSession(null);
    setEvents([]);
    poll();
    return () => { disposed = true; clearTimeout(timer); controller?.abort(); };
  }, [sessionId]);

  useEffect(() => {
    refresh().catch(failure => { setConnected(false); setError(failure.message); });
    return () => uploadRequest.current?.abort();
  }, [refresh]);

  /** Select a registered source and its newest analysis, keeping IDs and frame histories isolated. */
  function selectVideo(identifier) {
    setVideoId(identifier);
    setSessionId(library?.sessions.find(item => item.video_id === identifier)?.id || null);
    setError('');
  }

  /** Upload real File bytes with progress, cancellation and a server-side full-decoding validation phase. */
  function uploadFile(file) {
    if (!file) return;
    if (uploadRequest.current) { setError('A video upload is already in progress. Wait or cancel it before uploading another file.'); return; }
    if (operation.current) { setError('The current operation is finishing. Wait until Upload CCTV is available, then try again.'); return; }
    const extension = `.${file.name.split('.').at(-1).toLowerCase()}`;
    if (library && !library.limits.extensions.includes(extension)) { setError('Choose a supported video format: MP4, AVI, MOV, MKV, WebM, M4V or MPEG.'); return; }
    if (library && file.size > library.limits.max_upload_bytes) { setError(`This video exceeds the ${bytes(library.limits.max_upload_bytes)} upload limit. Export a shorter clip.`); return; }
    setError(''); setUpload({ name: file.name, progress: 0, validating: false });
    const xhr = new XMLHttpRequest();
    uploadRequest.current = xhr;
    xhr.open('POST', `/api/cctv/videos?filename=${encodeURIComponent(file.name)}`);
    xhr.setRequestHeader('Content-Type', 'application/octet-stream');
    xhr.upload.onprogress = event => { if (event.lengthComputable) setUpload({ name: file.name, progress: event.loaded / event.total, validating: event.loaded === event.total }); };
    xhr.onload = async () => {
      let result;
      try { result = JSON.parse(xhr.responseText); } catch { uploadRequest.current = null; setUpload(null); setError('Upload response was invalid. Refresh the library before retrying.'); return; }
      if (xhr.status !== 201) { uploadRequest.current = null; setUpload(null); setError(detail(result.detail)); return; }
      try { await refresh(); setVideoId(result.id); setSessionId(null); } catch (failure) { setError(failure.message); }
      finally { uploadRequest.current = null; setUpload(null); }
    };
    xhr.onerror = () => { uploadRequest.current = null; setUpload(null); setError('Upload connection lost. The incomplete upload is not an analyzed video. Retry after reconnecting.'); };
    xhr.onabort = () => { uploadRequest.current = null; setUpload(null); setError('Upload cancelled. No analysis was started.'); };
    xhr.send(file);
  }

  /** Serialize mutations and return success so the caller only navigates after acknowledged server operations. */
  async function mutate(path, body, method = 'POST') {
    if (operation.current) return null;
    operation.current = true; setBusy(true); setError('');
    try {
      const result = await request(path, { method, headers: { 'Content-Type': 'application/json' }, ...(body ? { body: JSON.stringify(body) } : {}) });
      await refresh();
      return result;
    } catch (failure) { setError(failure.message); return null; }
    finally { operation.current = false; setBusy(false); }
  }

  /** Create a new immutable analysis, rather than resetting identities while an old run is replayed. */
  async function start(workflow, options) {
    const validation = validateOptions(options);
    if (validation) { setError(validation); return null; }
    const result = await mutate('/api/cctv/sessions', { video_id: videoId, workflow, ...options });
    if (result) { setSession(result); setSessionId(result.id); }
    return result;
  }

  return { library, videoId, sessionId, session, events, connected, error, setError, upload, busy, refresh,
    video: library?.videos.find(item => item.id === videoId), selectVideo, setSessionId, setVideoId,
    uploadFile, cancelUpload: () => uploadRequest.current?.abort(), mutate, start };
}
