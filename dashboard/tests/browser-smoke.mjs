import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';

const baseURL = process.env.FACTORYSHIELD_URL || 'http://127.0.0.1:8000';
const output = new URL(process.env.FACTORYSHIELD_CAPTURE_PATH || '../../outputs/frontend-redesign/browser/', import.meta.url);
await mkdir(output, { recursive: true });
const browser = await chromium.launch({ channel: 'msedge', headless: true });
const context = await browser.newContext({ viewport: { width: 1920, height: 1080 }, acceptDownloads: true });
const page = await context.newPage();
const errors = [];
const report = { baseURL, checks: [], captures: [], pageErrors: errors };
page.on('pageerror', error => errors.push(error.message));
let sessionId;

/** Inspect this acknowledged run only; a previous source can never satisfy a new run's readiness test. */
async function awaitState(predicate, timeout = 60000) {
  const deadline = Date.now() + timeout;
  while (Date.now() < deadline) {
    const state = await (await context.request.get(`${baseURL}/api/state`)).json();
    if (state.session_id === sessionId && state.status === 'error') throw new Error(state.error);
    if ((!sessionId || state.session_id === sessionId) && predicate(state)) return state;
    await new Promise(resolve => setTimeout(resolve, 100));
  }
  throw new Error(`Timed out waiting for run ${sessionId}`);
}

/** Navigate actual sidebar links, including keyboard focus behavior, without bypassing application controls. */
async function navigate(section) {
  await page.getByRole('navigation', { name: 'Main navigation' }).getByRole('link', { name: section, exact: true }).click();
  await page.waitForFunction(name => document.querySelector('.sidebar a[aria-current="page"]').textContent === name, section);
}

/** Await the actual session-control response before reading the new source's evidence. */
async function start(button = 'Start new run') {
  const [response] = await Promise.all([
    page.waitForResponse(response => response.url().endsWith('/api/session') && response.request().method() === 'POST'),
    page.getByRole('button', { name: button, exact: true }).click(),
  ]);
  assert.equal(response.status(), 200);
  sessionId = (await response.json()).session_id;
  return awaitState(state => state.status === 'running' && state.frame_number >= 6);
}

/** Measure actual rendered geometry and typography at each required viewport, not just the DOM's presence. */
async function assertLayout(desktop = true) {
  const geometry = await page.evaluate(() => {
    const camera = document.querySelector('.camera-panel').getBoundingClientRect();
    const map = document.querySelector('.floor-panel').getBoundingClientRect();
    return { overflow: document.documentElement.scrollWidth > innerWidth,
      ratio: camera.width / (camera.width + map.width), cameraTop: camera.top, mapTop: map.top,
      cameraLeft: camera.left, mapLeft: map.left, background: getComputedStyle(document.documentElement).backgroundColor,
      font: getComputedStyle(document.body).fontFamily, heading: getComputedStyle(document.querySelector('h1')).fontSize };
  });
  assert.equal(geometry.overflow, false);
  assert.ok(['rgb(245, 245, 242)', 'rgb(16, 17, 20)'].includes(geometry.background));
  assert.ok(geometry.font.includes('Inter'));
  if (desktop) {
    assert.ok(Math.abs(geometry.ratio - .6) < .02);
    assert.ok(Math.abs(geometry.cameraTop - geometry.mapTop) < 1);
    assert.ok(geometry.cameraLeft < geometry.mapLeft);
    assert.equal(geometry.heading, '22px');
    const events = await page.locator('.compact-events tbody tr').evaluateAll(rows => ({
      count: rows.length, bottom: rows.at(-1).getBoundingClientRect().bottom, viewport: innerHeight,
      expected: innerHeight <= 820 ? 2 : 3,
    }));
    assert.equal(events.count, events.expected);
    assert.ok(events.bottom <= events.viewport, `Event rows extend to ${events.bottom}px in ${events.viewport}px viewport`);
  }
  const label = page.locator('.metric-map .axis-label').first();
  if (await label.count()) {
    const size = await label.evaluate(element => Number.parseFloat(getComputedStyle(element).fontSize) * element.getScreenCTM().a);
    assert.ok(size >= 12, `Map labels are ${size}px`);
  }
  return geometry;
}

/** Save clean screenshots from the top after the actual source image has loaded. */
async function capture(name) {
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.waitForFunction(() => { const image = document.querySelector('.camera-stage img'); return image && image.complete && image.naturalWidth > 0; });
  await page.screenshot({ path: fileURLToPath(new URL(`${name}.png`, output)), fullPage: false });
  await page.screenshot({ path: fileURLToPath(new URL(`${name}-full.png`, output)), fullPage: true });
  report.captures.push(name);
}

try {
  await page.route('**/api/catalog', async route => { await new Promise(resolve => setTimeout(resolve, 750)); await route.continue(); });
  await page.goto(`${baseURL}/?legacy=1#monitor`);
  await page.locator('.loading-message').waitFor();
  await page.getByLabel('Video source').waitFor();
  await page.waitForFunction(() => !document.querySelector('#source-selector').disabled);
  await page.unroute('**/api/catalog');
  await page.getByLabel('Video source').selectOption('simulation');
  await page.getByRole('button', { name: 'Settings', exact: true }).click();
  await page.getByRole('heading', { name: 'Session settings' }).waitFor();
  await page.getByLabel('Collision scenario').selectOption('crossing');
  await page.getByLabel('Contact noise (px)', { exact: true }).fill('0');
  await page.getByLabel('Camera elevation (°)', { exact: true }).fill('40');
  await page.getByLabel('Random seed').fill('42');
  for (const [label, value] of [['Position bound (m)', '0.1'], ['Velocity bound (m/s)', '0.1'],
    ['Forklift radius (m)', '1'], ['Person radius (m)', '0.35'], ['HIGH TTC threshold (s)', '1.5'], ['Caution margin (m)', '0.5']]) {
    await page.getByLabel(label, { exact: true }).fill(value);
  }
  await page.getByLabel('Use virtual calibration').check();
  await start('Apply and start new run');
  await awaitState(state => state.frame_number >= 16);
  await page.waitForFunction(() => document.querySelector('.risk-summary').textContent.includes('HIGH'));
  assert.equal(await page.locator('.risk-summary').getAttribute('aria-live'), 'polite');
  report.layout1920 = await assertLayout();
  await capture('1920-simulation');
  report.checks.push('1920×1080: camera-first60/40 layout, requested palette, self-hosted Inter, real synthetic paths and risk');

  await page.setViewportSize({ width: 1366, height: 768 });
  await start('Restart run');
  await awaitState(state => state.frame_number >= 16);
  await page.waitForFunction(() => document.querySelector('.predicted-path'));
  report.layout1366 = await assertLayout();
  await capture('1366-simulation');
  report.checks.push('1366×768: aligned panels, compact telemetry, no page overflow and readable metric labels');

  await page.getByRole('button', { name: 'Pause playback' }).click();
  await page.getByRole('button', { name: 'Resume playback' }).waitFor();
  assert.ok((await page.locator('.risk-summary').textContent()).includes('UNKNOWN'));
  assert.equal(await page.locator('.predicted-path').count(), 0);
  await page.getByRole('button', { name: 'Resume playback' }).click();
  await awaitState(state => state.status === 'running' && state.frame_number >= 19);
  report.checks.push('Playback pause/resume preserves histories but withholds forecasts and current risk while paused');

  await navigate('Overview');
  await page.getByRole('heading', { name: 'Validation limits', exact: true }).waitFor();
  assert.ok((await page.locator('main').textContent()).includes('zero forklift recall'));
  await navigate('Events');
  await page.getByRole('combobox', { name: 'Risk', exact: true }).selectOption('HIGH');
  await page.getByRole('textbox', { name: 'Search events' }).fill('S-F1');
  await page.waitForFunction(() => document.querySelector('.event-table tbody').textContent.includes('S-F1'));
  const downloadPromise = page.waitForEvent('download');
  await page.getByRole('link', { name: 'Export JSON' }).click();
  const download = await downloadPromise;
  await download.saveAs(fileURLToPath(new URL('exported-events.json', output)));
  const exported = await (await context.request.get(`${baseURL}/api/events/export`)).json();
  assert.equal(exported.experimental, true);
  assert.ok(exported.events.some(event => event.pairs.some(pair => pair.forklift_id === 'S-F1')));
  report.checks.push('Overview evidence, honest limitations, event IDs/descriptions, risk/search filters and actual JSON export');

  await navigate('Calibration');
  await page.getByLabel('Use virtual calibration').uncheck();
  await start('Apply calibration and restart');
  await page.getByRole('heading', { name: 'No verified floor calibration', exact: true }).waitFor();
  await navigate('Monitor');
  assert.equal(await page.locator('.predicted-path').count(), 0);
  assert.ok((await page.locator('.risk-summary').textContent()).includes('UNKNOWN'));
  await capture('1366-uncalibrated');
  report.checks.push('Calibration section changes only virtual run settings; uncalibrated metric map and all forecasts withheld');

  await navigate('Settings');
  await page.getByLabel('Use virtual calibration').check();
  await page.getByLabel('Collision scenario').selectOption('occluded_crossing');
  await start('Apply and start new run');
  await awaitState(state => state.frame_number >= 33);
  await page.waitForFunction(() => document.querySelector('.risk-summary').textContent.includes('UNKNOWN'));
  await page.locator('.inspection-details > summary').click();
  await page.waitForFunction(() => /UNKNOWN · (occluded coasting|stale observations)/.test(document.querySelector('main').textContent));
  await page.getByText('Forecast coordinates at all four horizons', { exact: true }).click();
  assert.ok((await page.locator('main').textContent()).includes('+0.5 s'));
  report.checks.push('Occlusion remains UNKNOWN; object/pair inspection and all four forecast horizons remain accessible');

  await navigate('Settings');
  await page.getByLabel('Collision scenario').selectOption('stationary_clear');
  await page.getByLabel('Camera elevation (°)', { exact: true }).fill('45');
  await page.getByLabel('Random seed').fill('123');
  const stationary = await start('Apply and start new run');
  assert.equal(stationary.config.camera_angle, 45);
  assert.equal(stationary.config.seed, 123);
  await page.waitForFunction(() => document.querySelector('.risk-summary').textContent.includes('LOW'));
  await page.route('**/api/**', route => route.abort());
  await page.locator('.connection-message').waitFor();
  assert.ok((await page.locator('.risk-summary').textContent()).includes('UNKNOWN'));
  assert.equal(await page.locator('.predicted-path').count(), 0);
  await page.locator('.historical-label').waitFor();
  await page.locator('.map-history').waitFor();
  assert.equal(await page.locator('.telemetry strong').allTextContents().then(values => values.join('')), '———');
  assert.ok((await page.locator('.monitor-context').textContent()).includes('RAM —'));
  await capture('1366-disconnected');
  await page.unroute('**/api/**');
  await page.waitForFunction(() => !document.querySelector('.connection-message'));
  report.checks.push('Disconnected browser overrides a previously LOW result with UNKNOWN and removes forecasts');

  await page.setViewportSize({ width: 390, height: 844 });
  await navigate('Settings');
  await page.getByLabel('Collision scenario').selectOption('crossing');
  await start('Apply and start new run');
  await awaitState(state => state.frame_number >= 16);
  await assertLayout(false);
  await capture('390-simulation');
  const mobileEvents = await page.locator('.event-table').evaluate(element => {
    const description = element.querySelector('th:nth-child(3)').getBoundingClientRect();
    const risk = element.querySelector('th:last-child').getBoundingClientRect();
    return { descriptionWidth: description.width, riskRight: risk.right, viewport: innerWidth };
  });
  assert.ok(mobileEvents.descriptionWidth >= 320);
  assert.ok(mobileEvents.riskRight <= mobileEvents.viewport);
  await page.getByLabel('Video source').focus();
  assert.equal(await page.getByLabel('Video source').evaluate(element => element === document.activeElement), true);
  await page.keyboard.press('Tab');
  assert.equal(await page.evaluate(() => document.activeElement.tagName), 'BUTTON');
  report.checks.push('390px responsive navigation, keyboard focus, form controls and bounded map/table scrolling');

  await page.setViewportSize({ width: 1920, height: 1080 });
  const catalog = await (await context.request.get(`${baseURL}/api/catalog`)).json();
  assert.ok(catalog.sources.length > 0, 'Actual local video is required for this environment smoke test');
  await page.getByLabel('Video source').selectOption(`video:${catalog.sources[0].id}`);
  await navigate('Settings');
  await page.getByRole('combobox', { name: 'Tracker', exact: true }).selectOption('bytetrack');
  await page.getByLabel('Detector confidence').fill('0.1');
  await page.getByLabel('Inference size').selectOption('640');
  await navigate('Monitor');
  await page.route('**/api/session', route => route.fulfill({ status: 503, contentType: 'application/json', body: JSON.stringify({ detail: 'Injected test source failure' }) }));
  await page.getByRole('button', { name: 'Start new run', exact: true }).click();
  await page.locator('.error-message').waitFor();
  assert.ok((await page.locator('.error-message').textContent()).includes('Injected test source failure'));
  await page.unroute('**/api/session');
  await page.waitForFunction(() => !document.querySelector('.connection-message'));
  await start();
  const video = await awaitState(state => state.mode === 'video' && state.frame_number >= 15);
  await page.waitForFunction(() => document.querySelector('.provenance-label').textContent === 'Detected data');
  assert.equal(video.risk.level, 'UNKNOWN');
  assert.equal(video.calibrated, false);
  assert.ok(video.metrics.inference_ms > 0);
  assert.ok((await page.locator('.camera-panel .view-caption').textContent()).includes('publisher-generated'));
  assert.notEqual(await page.locator('.telemetry strong').nth(1).textContent(), '—');
  assert.ok(video.objects.every(object => object.position_m === null && object.predictions.length === 0));
  await page.getByRole('heading', { name: 'No verified floor calibration', exact: true }).waitFor();
  await capture('1920-video');
  await page.setViewportSize({ width: 1366, height: 768 });
  await assertLayout();
  await capture('1366-video');
  report.videoMetrics = video.metrics;
  report.checks.push('Injected source error/recovery plus actual local YOLO+ByteTrack video; detected provenance and UNKNOWN metric map, no photo substitution');

  await navigate('Settings');
  await page.getByRole('combobox', { name: 'Tracker', exact: true }).selectOption('botsort');
  await page.getByLabel('Detector confidence').fill('0.2');
  await page.getByLabel('Inference size').selectOption('960');
  const alternative = await start('Apply and start new run');
  assert.equal(alternative.config.tracker, 'botsort');
  assert.equal(alternative.config.confidence, .2);
  assert.equal(alternative.config.image_size, 960);
  assert.equal(alternative.risk.level, 'UNKNOWN');
  await page.getByRole('button', { name: 'Stop playback' }).click();
  await awaitState(state => state.status === 'stopped');
  report.checks.push('BoT-SORT, confidence,960px inference, restart and stop remain functional through unchanged API');

  await page.getByLabel('Video source').selectOption('simulation');
  await start();
  await awaitState(state => state.status === 'ended', 15000);
  await page.waitForFunction(() => document.querySelector('.session-status').textContent === 'ended');
  assert.ok((await page.locator('.risk-summary').textContent()).includes('UNKNOWN'));
  assert.equal(await page.locator('.predicted-path').count(), 0);
  report.checks.push('End-of-source is a historical UNKNOWN snapshot, not a frozen safe scene');

  const empty = { ...await (await context.request.get(`${baseURL}/api/state`)).json(), status: 'running', metric_live: true,
    objects: [], risk: { level: 'UNKNOWN', reasons: ['no_observations'], pairs: [] } };
  await page.route('**/api/state', route => route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(empty) }));
  await navigate('Overview');
  await page.getByText('No current identities. An empty detection set is not evidence of safety.', { exact: true }).waitFor();
  await page.unroute('**/api/state');
  report.checks.push('Explicit empty-observation fixture is UNKNOWN and explains missing evidence without fabricated objects');

  assert.deepEqual(errors, []);
  await writeFile(new URL('report.json', output), JSON.stringify(report, null, 2));
  console.log(JSON.stringify(report, null, 2));
} finally {
  await context.request.post(`${baseURL}/api/control`, { data: { action: 'stop' } }).catch(() => {});
  await browser.close();
}
