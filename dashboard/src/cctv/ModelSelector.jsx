import React from 'react';

/** Select a hash-registered model for future jobs while retaining the current session's original version. */
export function ModelSelector({ options, setOptions, library, session }) {
  const models = library?.models || [];
  return (
    <section className="analysis-settings">
      <div className="section-title">
        <h2>Model version</h2>
      </div>
      <div className="cctv-settings-grid">
        <label>
          Model for new analyses
          <select
            aria-label="Model for new analyses"
            value={options.model_id || 'v1'}
            onChange={(event) =>
              setOptions({ ...options, model_id: event.target.value })
            }
          >
            {models.length ? (
              models.map((model) => (
                <option
                  key={model.id}
                  value={model.id}
                  disabled={!model.available}
                >
                  {model.name}
                  {model.available ? '' : ' · unavailable'}
                </option>
              ))
            ) : (
              <option value="v1">V1 · Custom YOLO11n</option>
            )}
          </select>
        </label>
      </div>
      <p>
        Current record: {session?.model_name || 'No analysis selected'} ·{' '}
        {session?.inference_backend ||
          (session ? 'CPU · legacy record' : 'CPU')}
        .
      </p>
      {session?.model_sha256 && (
        <p>
          Weight SHA-256:{' '}
          <code style={{ overflowWrap: 'anywhere' }}>
            {session.model_sha256}
          </code>
        </p>
      )}
      {options.confidence > options.track_low_confidence && (
        <p role="status">
          Detector confidence exceeds the tracker’s low threshold.
          Low-confidence association candidates will be discarded.
        </p>
      )}
      <p>
        V1 remains the default. V2 requires verified training and comparative
        evaluation before it becomes available.
      </p>
    </section>
  );
}
