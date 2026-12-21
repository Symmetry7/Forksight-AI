import test from 'node:test';
import assert from 'node:assert/strict';
import { eventDescription, eventObjectIds, measurement, presentState, previewPoint, sourceKey, sourceLabel, ttcText } from '../src/presentation.js';

const state = { status: 'running', metric_live: true, risk: { level: 'LOW', pairs: [] },
  objects: [{ reliable: true, speed_m_s: 1, velocity_m_s: [1, 0], predictions: [{ horizon_s: 1 }] }] };

test('absent measurements are never converted to zero', () => {
  for (const value of [null, undefined, NaN, Infinity, '0']) assert.equal(measurement(value), '—');
  assert.equal(measurement(0), '0.00');
});

test('disconnection, browser staleness and paused playback always present UNKNOWN', () => {
  for (const [input, connected, received] of [[state, false, 1000], [state, true, 0], [{ ...state, status: 'paused' }, true, 2000],
    [{ ...state, metric_live: false }, true, 2000], [{ ...state, evidence_age_s: 1.6 }, true, 2000]]) {
    const output = presentState(input, connected, received, 2000);
    assert.equal(output.risk.level, 'UNKNOWN');
    assert.equal(output.metric_live, false);
    assert.equal(output.evidence_current, false);
    assert.equal(output.objects[0].speed_m_s, null);
    assert.deepEqual(output.objects[0].predictions, []);
  }
  assert.equal(state.risk.level, 'LOW');
  const current = presentState(state, true, 2000, 2000);
  assert.equal(current.evidence_current, true);
  assert.deepEqual(current.risk, state.risk);
  assert.deepEqual(current.objects, state.objects);
  assert.equal(state.evidence_current, undefined);
});

test('unavailable TTC differs from valid no contact within the horizon', () => {
  assert.equal(ttcText({ level: 'UNKNOWN', ttc_s: null }), 'Unavailable');
  assert.equal(ttcText({ level: 'LOW', ttc_s: null }), 'No contact ≤3 s');
  assert.equal(ttcText({ level: 'HIGH', ttc_s: 0 }), '0.00 s');
});

test('event rows expose actual pair IDs and never invent aisle entry or example records', () => {
  const event = { level: 'HIGH', reasons: ['supplied_objects_only_not_scene_coverage'], pairs: [
    { forklift_id: 'T-8', pedestrian_id: 'T-2', level: 'HIGH', reasons: ['possible_footprint_contact_soon'] },
    { forklift_id: 'T-8', pedestrian_id: 'T-3', level: 'LOW' },
  ] };
  assert.deepEqual(eventObjectIds(event), ['T-8', 'T-2', 'T-3']);
  assert.equal(eventDescription(event), 'Possible footprint contact within HIGH threshold');
  assert.deepEqual(eventObjectIds({}), []);
  assert.equal(eventDescription({ reasons: ['backend_failure'] }), 'backend failure');
});

test('source names preserve the catalog and separate selected configuration from source evidence', () => {
  const catalog = { sources: [{ id: 'clip_1', label: 'Local verified filename' }] };
  const config = { mode: 'video', source_id: 'clip_1' };
  assert.equal(sourceKey(config), 'video:clip_1');
  assert.equal(sourceLabel(config, catalog), 'Local verified filename');
  assert.equal(sourceLabel({ mode: 'simulation' }, catalog), 'Warehouse simulation');
  assert.equal(sourceLabel(null, catalog), 'No active source');
});

test('preview trails use only the supplied calibration and reject invalid display projections', () => {
  assert.deepEqual(previewPoint([2, 3], [[2, 0, 10], [0, 2, 5], [0, 0, 1]]), [14, 11]);
  assert.equal(previewPoint([2, 3], null), null);
  assert.equal(previewPoint([2, 3], [[1, 0, 0], [0, 1, 0], [0, 0, 0]]), null);
});
