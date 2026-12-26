import React from 'react';
import { bytes } from './format';
import { OPTION_FIELDS } from './options';

/** Configure the existing detector/association and experimental risk bounds without rewriting any CV implementation. */
export function AnalysisSettings({ options, setOptions, library }) {
  const fields = OPTION_FIELDS;
  return (
    <section className="analysis-settings">
      <div className="section-title">
        <h2>New analysis settings</h2>
        <span>Existing sessions are not changed</span>
      </div>
      <div className="settings-explanation">
        <p>
          Custom YOLO11n and class-aware tracking run locally on CPU. Lowering
          thresholds can increase false positives; it does not establish
          forklift recall.
        </p>
        <p>
          Track low &lt; high ≤ new identity. Bounds above 0.5 m position or
          0.75 m/s velocity cause the existing risk engine to abstain. Circular
          footprints do not accurately model forks, loads or body orientation.
        </p>
      </div>
      <div className="cctv-settings-grid">
        <label>
          Tracker
          <select
            value={options.tracker}
            onChange={(event) =>
              setOptions({ ...options, tracker: event.target.value })
            }
          >
            <option value="bytetrack">ByteTrack</option>
            <option value="botsort">BoT-SORT</option>
          </select>
        </label>
        <label>
          Inference size
          <select
            value={options.image_size}
            onChange={(event) =>
              setOptions({ ...options, image_size: Number(event.target.value) })
            }
          >
            <option value="640">640 px</option>
            <option value="960">960 px · slower on CPU</option>
          </select>
        </label>
        {fields.map(([label, name, minimum, maximum, step]) => (
          <label key={name}>
            {label}
            <input
              type="number"
              min={minimum}
              max={maximum}
              step={step}
              value={options[name]}
              onChange={(event) =>
                setOptions({
                  ...options,
                  [name]:
                    event.target.value === '' ? '' : Number(event.target.value),
                })
              }
            />
          </label>
        ))}
      </div>
      <div className="storage-summary">
        <h3>Local storage budget</h3>
        <p>
          {bytes(library?.limits.used_bytes)} used /{' '}
          {bytes(library?.limits.max_storage_bytes)} application limit ·{' '}
          {bytes(library?.limits.free_bytes)} disk free.
        </p>
        <p>
          Per upload: {bytes(library?.limits.max_upload_bytes)}, 10 minutes or
          18,000 frames, whichever comes first. The archive reserves{' '}
          {bytes(library?.limits.min_free_bytes)} of free disk space. Deleting
          an uploaded source is explicit.
        </p>
      </div>
    </section>
  );
}
