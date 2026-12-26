import test from 'node:test';
import assert from 'node:assert/strict';
import { pollInterval, retainEqual, shouldRefreshEvents } from '../src/polling.js';
import { OPTION_FIELDS, validateOptions } from '../src/cctv/options.js';
import { evidenceReason } from '../src/cctv/format.js';

const valid = Object.fromEntries(OPTION_FIELDS.map(([, name, minimum]) => [name, minimum]));
Object.assign(valid, { track_high_confidence: .25, track_new_confidence: .3, image_size: 640, tracker: 'bytetrack' });

test('active jobs poll quickly and idle/terminal sessions back off', () => {
  for (const status of ['queued', 'processing', 'cancelling', 'running', 'starting']) assert.equal(pollInterval(status), 400);
  for (const status of [null, 'completed', 'cancelled', 'paused', 'error', 'interrupted']) assert.equal(pollInterval(status), 5000);
});

test('identical snapshots preserve object identity while changed evidence updates', () => {
  const previous = { risk: 'UNKNOWN', frames: [1] };
  assert.equal(retainEqual(previous, { risk: 'UNKNOWN', frames: [1] }), previous);
  const incoming = { risk: 'UNKNOWN', frames: [1, 2] };
  assert.equal(retainEqual(previous, incoming), incoming);
});

test('incident lists refresh only when selected session evidence advances', () => {
  const previous = { id: 'session', status: 'processing', processed_frames: 1 };
  assert.equal(shouldRefreshEvents(null, null), false);
  assert.equal(shouldRefreshEvents(null, previous), true);
  assert.equal(shouldRefreshEvents(previous, { ...previous }), false);
  assert.equal(shouldRefreshEvents(previous, { ...previous, processed_frames: 2 }), true);
  assert.equal(shouldRefreshEvents(previous, { ...previous, status: 'completed' }), true);
  assert.equal(shouldRefreshEvents(previous, { ...previous, id: 'other' }), true);
});

test('analysis settings reject cleared, nonfinite and out-of-range drafts', () => {
  assert.equal(validateOptions(valid), '');
  for (const [, name, minimum, maximum] of OPTION_FIELDS) {
    for (const value of ['', ' ', null, NaN, Infinity, minimum - .01, maximum + .01]) {
      assert.ok(validateOptions({ ...valid, [name]: value }), `${name}: ${value}`);
    }
  }
  assert.match(validateOptions({ ...valid, track_low_confidence: .3 }), /low < high/);
});

test('unknown evidence remains human-readable and never becomes a safe claim', () => {
  assert.match(evidenceReason('no_supplied_cross_class_pairs_not_evidence_of_safety'), /does not establish a clear scene/);
  assert.equal(evidenceReason('capture_timestamps_unverified'), 'capture timestamps unverified');
});
