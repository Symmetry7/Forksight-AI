import test from 'node:test';
import assert from 'node:assert/strict';
import { archiveSelection, bytes, clock, contactTime, detail, imagePoint, isReferencePoint, number, referenceCoordinate } from '../src/cctv/format.js';

test('CCTV measurements distinguish unavailable data and valid zero', () => {
  assert.equal(number(null), '—');
  assert.equal(number(NaN), '—');
  assert.equal(number('1'), '—');
  assert.equal(number(0, 2, ' m'), '0.00 m');
  assert.equal(bytes(1024 ** 3), '1.00 GiB');
});

test('CCTV navigation preserves capture seconds and unavailable TTC', () => {
  assert.equal(contactTime({ level: 'LOW', ttc_s: null, horizon_s: 5 }), 'No contact ≤5 s');
  assert.equal(clock(65.23), '01:05.23');
  assert.equal(clock(null), '—');
  assert.equal(contactTime({ level: 'UNKNOWN', ttc_s: null }), 'Unavailable');
  assert.equal(contactTime({ level: 'LOW', ttc_s: null }), 'No contact ≤3 s');
  assert.equal(contactTime({ level: 'HIGH', ttc_s: 0 }), '0.00 s');
});

test('reference picking accounts for letterboxing and rejects points outside the actual image', () => {
  const bounds = { left: 10, top: 20, width: 400, height: 400 };
  assert.deepEqual(imagePoint(210, 220, bounds, [640, 360]), [320, 180]);
  assert.equal(imagePoint(210, 25, bounds, [640, 360]), null);
  assert.equal(detail([{ msg: 'Known floor references are required' }]), 'Known floor references are required');
});

test('archive selection restores the investigation without accepting stale or cross-source sessions', () => {
  const library = { videos: [{ id: 'new' }, { id: 'old' }], sessions: [{ id: 'new-run', video_id: 'new' }, { id: 'old-run', video_id: 'old' }] };
  assert.deepEqual(archiveSelection(library, { videoId: 'old', sessionId: 'old-run' }), { videoId: 'old', sessionId: 'old-run' });
  assert.deepEqual(archiveSelection(library, { videoId: 'old', sessionId: 'new-run' }), { videoId: 'old', sessionId: 'old-run' });
  assert.deepEqual(archiveSelection(library, { videoId: 'deleted', sessionId: 'deleted' }), { videoId: 'new', sessionId: 'new-run' });
  assert.deepEqual(archiveSelection({ videos: [], sessions: [] }, null), { videoId: null, sessionId: null });
});

test('keyboard floor references never convert unentered coordinates into assumed zero', () => {
  const first = referenceCoordinate([], 3, 1, '0');
  assert.equal(first.length, 4);
  assert.equal(isReferencePoint(first[3]), false);
  assert.deepEqual(first[0], ['', '']);
  const complete = referenceCoordinate(first, 3, 0, '40');
  assert.deepEqual(complete[3], [40, 0]);
  assert.equal(isReferencePoint(complete[3]), true);
  assert.equal(isReferencePoint(referenceCoordinate(complete, 3, 0, '')[3]), false);
  assert.equal(isReferencePoint([NaN, 1]), false);
  assert.equal(isReferencePoint([null, 1]), false);
});
