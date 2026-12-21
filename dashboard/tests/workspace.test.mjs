import test from 'node:test';
import assert from 'node:assert/strict';
import { isSimulationWorkspace } from '../src/workspace.js';

test('only an explicit simulation request opens the legacy application', () => {
  for (const query of ['', '?workspace=cctv', '?workspace=', '?workspace=settings', '?legacy=0', '?legacy=false', '?unrelated=1']) {
    assert.equal(isSimulationWorkspace(query), false, query);
  }
  assert.equal(isSimulationWorkspace('?workspace=simulation'), true);
  assert.equal(isSimulationWorkspace('?legacy=1'), true);
  assert.equal(isSimulationWorkspace('?workspace=cctv&legacy=1'), false);
});
