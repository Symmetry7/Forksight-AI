import assert from 'node:assert/strict';
import test from 'node:test';
import { parseZones } from '../src/cctv/options.js';

test('measured zone settings preserve unconfirmed planes and reject malformed identities', () => {
  const zone = { id: 'machine-a', kind: 'restricted_machinery', points_m: [[0, 0], [1, 0], [1, 1]], plane_confirmed: false };
  assert.deepEqual(parseZones(JSON.stringify([zone])), [zone]);
  assert.deepEqual(parseZones('[]'), []);
  for (const value of [null, {}, [null], [zone, zone], [{ ...zone, kind: 'invented' }], [{ ...zone, plane_confirmed: 'false' }], [{ ...zone, points_m: [[0, 0]] }]]) {
    assert.throws(() => parseZones(JSON.stringify(value)));
  }
  assert.throws(() => parseZones('['));
});
