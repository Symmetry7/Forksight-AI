import React from 'react';
import { Icon } from '../components/Shared';
import { number } from './format';

/** Report measured processing/observation counts with scope, not invented detector accuracy or safety probabilities. */
export function AnalysisSummary({ session, events }) {
  if (!session)
    return (
      <div className="workspace-empty">
        <Icon name="analytics" />
        <h2>No analysis selected</h2>
        <p>
          Process an uploaded video to inspect its recorded performance and
          evidence coverage.
        </p>
      </div>
    );
  return (
    <section className="analysis-summary">
      <div className="section-title">
        <h2>{session.filename}</h2>
        <span>
          {session.status} · {session.id.slice(0, 8)}
        </span>
      </div>
      <dl className="summary-ledger">
        <div>
          <dt>Analyzed frames</dt>
          <dd>
            {session.processed_frames} / {session.total_frames}
            {session.partial ? ' · partial record' : ''}
          </dd>
        </div>
        <div>
          <dt>Measured throughput</dt>
          <dd>{number(session.throughput_fps, 2, ' FPS')}</dd>
        </div>
        <div>
          <dt>Latest inference latency</dt>
          <dd>{number(session.inference_ms, 2, ' ms')}</dd>
        </div>
        <div>
          <dt>Observed track samples</dt>
          <dd>{session.valid_tracking_observations}</dd>
        </div>
        <div>
          <dt>Reliable motion samples</dt>
          <dd>{session.reliable_motion_observations}</dd>
        </div>
        <div>
          <dt>Recorded transitions</dt>
          <dd>{events.length}</dd>
        </div>
        <div>
          <dt>Recorded HIGH / CAUTION frames</dt>
          <dd>
            {session.risk_frames.HIGH || 0} / {session.risk_frames.CAUTION || 0}
          </dd>
        </div>
        <div>
          <dt>UNKNOWN frames</dt>
          <dd>{session.risk_frames.UNKNOWN || 0}</dd>
        </div>
        <div>
          <dt>Calibration</dt>
          <dd>
            {session.calibration
              ? `User measured · ${session.calibration.version.slice(0, 8)} · unverified`
              : 'Absent · metric assessment unavailable'}
          </dd>
        </div>
      </dl>
      <div className="summary-limitations">
        <h3>Interpretation limits</h3>
        <p>
          Track samples are observations, not verified correct identities. These
          counts do not measure detector recall, IDF1 or collision-detection
          accuracy. Throughput includes decoding, model startup, tracking and
          persistence, not just neural inference.
        </p>
        <p>
          The earlier diagnostic windows had zero forklift recall and zero
          forklift IDF1, with shelving false positives. A missing forklift
          cannot produce a reliable conflict assessment. Uploaded footage has no
          independently verified provenance or annotations.
        </p>
        <p>
          Timebase: {session.metadata.timestamp_basis}. Unverified decoder
          timing withholds motion and metric risk. Lens distortion and actual
          floor contacts are not independently verified. No accident probability
          or deployment-readiness claim is made.
        </p>
      </div>
      <div className="export-actions">
        <a href={`/api/cctv/sessions/${session.id}/export/json`} download>
          Export analysis record
          <Icon name="download" />
        </a>
        <a href={`/api/cctv/sessions/${session.id}/export/csv`} download>
          Export incident CSV
          <Icon name="download" />
        </a>
      </div>
    </section>
  );
}
