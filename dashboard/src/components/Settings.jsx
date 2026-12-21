import React from 'react';
import { humanize } from '../presentation';
import { Icon, NumberField } from './Shared';

/** Reuse all original run settings in a dedicated operational form, keeping active and draft settings distinct. */
export function Settings({ config, setConfig, catalog, busy, start }) {
  const simulation = config.mode === 'simulation';
  return <form className="settings-form" onSubmit={event => { event.preventDefault(); start(); }}>
    <section className="settings-section"><div><h2>{simulation ? 'Simulation observations' : 'Detection and tracking'}</h2><p>Changes apply when you start a new run. Current source history is not edited.</p></div>
      <div className="settings-fields">
        {simulation ? <>
          <label className="field"><span>Collision scenario</span><select value={config.scenario} onChange={event => setConfig({ ...config, scenario: event.target.value })}>
            {(catalog?.scenarios || ['crossing']).map(name => <option key={name} value={name}>{humanize(name)}</option>)}</select></label>
          <NumberField label="Contact noise (px)" name="noise_px" config={config} setConfig={setConfig} min={0} max={3} step={0.25} />
          <NumberField label="Camera elevation (°)" name="camera_angle" config={config} setConfig={setConfig} min={15} max={75} step={5} />
          <NumberField label="Random seed" name="seed" config={config} setConfig={setConfig} min={0} max={2147483647} step={1} />
          <label className="checkbox"><input type="checkbox" checked={config.calibration_enabled} onChange={event => setConfig({ ...config, calibration_enabled: event.target.checked })} />Use virtual calibration</label>
          <p className="field-note full-width">Exact synthetic identities, not measured tracker accuracy. Disabling calibration demonstrates UNKNOWN.</p>
        </> : <>
          <label className="field"><span>Tracker</span><select value={config.tracker} onChange={event => setConfig({ ...config, tracker: event.target.value })}><option value="bytetrack">ByteTrack</option><option value="botsort">BoT-SORT</option></select></label>
          <NumberField label="Detector confidence" name="confidence" config={config} setConfig={setConfig} min={0} max={1} step={0.05} />
          <label className="field"><span>Inference size</span><select value={config.image_size} onChange={event => setConfig({ ...config, image_size: Number(event.target.value) })}><option value={640}>640 px</option><option value={960}>960 px · slower on CPU</option></select></label>
          {config.source_id === 'webcam' && <NumberField label="Camera index" name="camera_index" config={config} setConfig={setConfig} min={0} max={8} step={1} />}
          <p className="field-note full-width">Local custom YOLO11n · CPU. No verified metric calibration for video. Webcam capture has not been physically tested.</p>
        </>}
      </div>
    </section>
    <section className="settings-section"><div><h2>Experimental risk parameters</h2><p>Assumed bounds and circular footprints, not calibrated probabilities or safety distances.</p></div>
      <div className="settings-fields">
        <NumberField label="Position bound (m)" name="position_uncertainty_m" config={config} setConfig={setConfig} min={0} max={1} step={0.05} />
        <NumberField label="Velocity bound (m/s)" name="velocity_uncertainty_m_s" config={config} setConfig={setConfig} min={0} max={1.5} step={0.05} />
        <NumberField label="Forklift radius (m)" name="forklift_radius_m" config={config} setConfig={setConfig} min={0.1} max={3} />
        <NumberField label="Person radius (m)" name="pedestrian_radius_m" config={config} setConfig={setConfig} min={0.1} max={1} step={0.05} />
        <NumberField label="HIGH TTC threshold (s)" name="high_ttc_s" config={config} setConfig={setConfig} min={0.1} max={3} />
        <NumberField label="Caution margin (m)" name="caution_clearance_m" config={config} setConfig={setConfig} min={0} max={2} />
        <p className="field-note full-width">The existing engine rejects position bounds above 0.5 m or velocity bounds above 0.75 m/s. Forks, loads and body orientation are not modelled. These settings cannot calibrate a video.</p>
      </div>
    </section>
    <div className="form-actions"><button className="primary" disabled={busy || !catalog} type="submit"><Icon name="restart" />Apply and start new run</button><p>Resets IDs, observations and event history. Export events first if needed.</p></div>
  </form>;
}
