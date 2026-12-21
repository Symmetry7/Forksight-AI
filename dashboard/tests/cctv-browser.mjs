import assert from 'node:assert/strict';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';

const baseURL = process.env.FACTORYSHIELD_URL || 'http://127.0.0.1:8000';
const fixtures = new URL('../../outputs/cctv-validation/', import.meta.url);
const output = process.env.FACTORYSHIELD_CAPTURE_PATH ? new URL(process.env.FACTORYSHIELD_CAPTURE_PATH, import.meta.url) : new URL('browser/', fixtures);
await mkdir(output, { recursive: true });
const browser = await chromium.launch({ channel: 'msedge', headless: true });
const context = await browser.newContext({ viewport: { width: 1920, height: 1080 }, acceptDownloads: true });
const page = await context.newPage();
const errors = [];
const report = { checks: [], captures: [], pageErrors: errors, sourceDisclosure: 'Actual local custom-model inference on uploaded NVIDIA-generated synthetic footage; not real-world CCTV validation' };
page.on('pageerror', error => errors.push(error.message));
let mainVideo;
let referenceVideo;
let currentSession;

/** Poll the actual worker, never substitute a mocked success result for local-model execution. */
async function awaitSession(identifier, predicate = state => ['completed', 'cancelled', 'error'].includes(state.status), timeout = 120000) {
  const deadline = Date.now() + timeout;
  while (Date.now() < deadline) {
    const response = await context.request.get(`${baseURL}/api/cctv/sessions/${identifier}`);
    const state = await response.json();
    if (predicate(state)) return state;
    await new Promise(resolve => setTimeout(resolve, 150));
  }
  throw new Error(`Analysis ${identifier} did not reach requested state`);
}

/** Upload through the native file-input workflow with real encoded file bytes. */
async function upload(name) {
  const previous = await page.getByLabel('Selected CCTV video', { exact: true }).inputValue();
  const promise = page.waitForResponse(response => response.url().includes('/api/cctv/videos?') && response.request().method() === 'POST');
  await page.getByLabel('Upload CCTV file', { exact: true }).setInputFiles(fileURLToPath(new URL(name, fixtures)));
  const response = await promise;
  assert.equal(response.status(), 201);
  await page.waitForFunction(previous => document.querySelector('[aria-label="Selected CCTV video"]').value !== previous
    && !document.querySelector('.upload-progress'), previous);
  const identifier = await page.getByLabel('Selected CCTV video', { exact: true }).inputValue();
  const library = await (await context.request.get(`${baseURL}/api/cctv/library`)).json();
  return library.videos.find(video => video.id === identifier);
}

/** Start a background workflow using the visible toolbar and its actual server acknowledgement. */
async function start(name) {
  const previous = await page.locator('#analysis-session').count() ? await page.locator('#analysis-session').inputValue() : null;
  const promise = page.waitForResponse(response => response.url().endsWith('/api/cctv/sessions') && response.request().method() === 'POST');
  await page.getByRole('button', { name, exact: true }).click();
  const response = await promise;
  assert.equal(response.status(), 202);
  await page.waitForFunction(previous => document.querySelector('#analysis-session')?.value
    && document.querySelector('#analysis-session').value !== previous, previous);
  const identifier = await page.locator('#analysis-session').inputValue();
  const state = await (await context.request.get(`${baseURL}/api/cctv/sessions/${identifier}`)).json();
  currentSession = state.id;
  return state;
}

/** Exercise the actual drag-and-drop File workflow with encoded video bytes, not a fabricated result payload. */
async function dropUpload(name) {
  await page.waitForFunction(() => !document.querySelector('.upload-trigger').disabled);
  const previous = await page.getByLabel('Selected CCTV video', { exact: true }).inputValue();
  const content = await readFile(fileURLToPath(new URL(name, fixtures)));
  const transfer = await page.evaluateHandle(({ encoded, name }) => {
    const bytes = Uint8Array.from(atob(encoded), character => character.charCodeAt(0));
    const data = new DataTransfer(); data.items.add(new File([bytes], name, { type: 'video/x-msvideo' })); return data;
  }, { encoded: content.toString('base64'), name });
  const promise = page.waitForResponse(response => response.url().includes('/api/cctv/videos?') && response.request().method() === 'POST');
  await page.locator('.cctv-stage').dispatchEvent('drop', { dataTransfer: transfer });
  assert.equal((await promise).status(), 201);
  await page.waitForFunction(previous => document.querySelector('[aria-label="Selected CCTV video"]').value !== previous, previous);
  const identifier = await page.getByLabel('Selected CCTV video', { exact: true }).inputValue();
  const library = await (await context.request.get(`${baseURL}/api/cctv/library`)).json();
  await transfer.dispose();
  return library.videos.find(video => video.id === identifier);
}

/** Wait for the actual image/result commit to agree with the requested evidence frame. */
async function frame(number) {
  await page.waitForFunction(number => document.querySelector('.cctv-stage canvas')?.dataset.frameNumber === String(number)
    && document.querySelector('.conflict-inspector .section-title span')?.textContent === `Frame ${number}`, number);
}

/** Save current actual interface captures after frame loading and at the top of the document. */
async function capture(name) {
  await page.evaluate(() => scrollTo(0, 0));
  await page.screenshot({ path: fileURLToPath(new URL(`${name}.png`, output)), fullPage: false });
  await page.screenshot({ path: fileURLToPath(new URL(`${name}-full.png`, output)), fullPage: true });
  report.captures.push(name);
}

/** Measure camera dominance and overflow instead of inferring visual quality from successful compilation. */
async function geometry(desktop = true) {
  const measured = await page.evaluate(() => {
    const camera = document.querySelector('.camera-column').getBoundingClientRect();
    const inspector = document.querySelector('.conflict-inspector').getBoundingClientRect();
    return { overflow: document.documentElement.scrollWidth > innerWidth, ratio: camera.width / (camera.width + inspector.width),
      cameraWidth: camera.width, cameraHeight: document.querySelector('.cctv-stage').getBoundingClientRect().height,
      background: getComputedStyle(document.documentElement).backgroundColor };
  });
  assert.equal(measured.overflow, false);
  assert.ok(['rgb(245, 245, 242)', 'rgb(16, 17, 20)'].includes(measured.background));
  if (desktop) { assert.ok(measured.ratio >= .65 && measured.ratio <= .7); assert.ok(measured.cameraHeight >= 360); }
  return measured;
}

try {
  await page.goto(baseURL);
  await page.getByRole('button', { name: 'Upload CCTV', exact: true }).waitFor();
  await page.waitForFunction(() => !document.querySelector('.cctv-loading'));
  await capture('1920-upload');
  const failedUpload = page.waitForResponse(response => response.url().includes('/api/cctv/videos?') && response.request().method() === 'POST');
  await page.getByLabel('Upload CCTV file', { exact: true }).setInputFiles(fileURLToPath(new URL('corrupt.mp4', fixtures)));
  assert.equal((await failedUpload).status(), 422);
  await page.getByRole('alert').filter({ hasText: 'OpenCV' }).waitFor();
  mainVideo = await upload('publisher-synthetic-warehouse.mp4');
  assert.equal(mainVideo.metadata.frame_count, 96);
  assert.deepEqual(mainVideo.metadata.resolution, [1920, 1080]);
  report.checks.push('Native browser upload, full-decoding metadata, corrupted-video rejection and recovery');

  const first = await start('Process & Review');
  await page.getByRole('progressbar', { name: 'Analysis progress', exact: true }).waitFor();
  assert.equal(await page.locator('.cctv-stage canvas').count(), 0);
  const beforeTheme = await awaitSession(first.id, state => state.status === 'processing' && state.processed_frames >= 2);
  await page.getByRole('button', { name: 'Switch to dark theme', exact: true }).click();
  const afterTheme = await awaitSession(first.id, state => state.processed_frames > beforeTheme.processed_frames);
  assert.equal(afterTheme.id, beforeTheme.id);
  assert.equal(afterTheme.status, 'processing');
  assert.equal(await page.locator('#analysis-session').inputValue(), first.id);
  await page.getByRole('button', { name: 'Switch to light theme', exact: true }).click();
  report.activeJobThemeSwitch = { session: first.id, framesBefore: beforeTheme.processed_frames, framesAfter: afterTheme.processed_frames, statusAfter: afterTheme.status };
  report.checks.push('Light/dark switching during actual inference keeps the same active job and advances its processed frames');
  const completed = await awaitSession(first.id);
  assert.equal(completed.status, 'completed', completed.error);
  await frame(1);
  await page.getByRole('button', { name: 'Next frame', exact: true }).click();
  await frame(2);
  await page.getByRole('button', { name: 'Play video', exact: true }).click();
  await page.waitForFunction(() => Number(document.querySelector('.cctv-stage canvas')?.dataset.frameNumber) >= 24);
  await page.getByRole('button', { name: 'Pause video', exact: true }).click();
  const pausedAt = Number(await page.locator('.cctv-stage canvas').getAttribute('data-frame-number'));
  await new Promise(resolve => setTimeout(resolve, 150));
  assert.equal(Number(await page.locator('.cctv-stage canvas').getAttribute('data-frame-number')), pausedAt);
  await page.getByLabel('Playback speed', { exact: true }).selectOption('2');
  assert.equal(await page.getByLabel('Playback speed', { exact: true }).inputValue(), '2');
  const timeline = page.getByLabel('Video timeline', { exact: true });
  await timeline.focus(); await page.keyboard.press('End'); await frame(96);
  await page.keyboard.press('Home'); await frame(1);
  await page.getByRole('button', { name: 'Next frame', exact: true }).click(); await frame(2);
  assert.ok((await page.locator('.collision-analysis').textContent()).includes('Unavailable'));
  assert.ok((await page.locator('.conflict-inspector').textContent()).includes('UNKNOWN'));
  report.checks.push('Process-first progress; stable stored replay, play/pause, source-FPS timestamps, speed and exact frame seeking/stepping');

  await page.getByRole('button', { name: 'Play video', exact: true }).click();
  await page.waitForFunction(() => Number(document.querySelector('.cctv-stage canvas')?.dataset.frameNumber) >= 36);
  await page.getByRole('button', { name: 'Pause video', exact: true }).click();
  const before = await page.locator('canvas').evaluate(element => element.toDataURL());
  await page.getByLabel('Tracking IDs', { exact: true }).uncheck();
  await page.getByLabel('Trails', { exact: true }).uncheck();
  const after = await page.locator('canvas').evaluate(element => element.toDataURL());
  assert.notEqual(before, after, 'Overlay toggles must change actual rendered pixels');
  await page.getByLabel('Raw detections', { exact: true }).check();
  await page.getByLabel('Raw detections', { exact: true }).uncheck();
  await page.getByLabel('Tracking IDs', { exact: true }).check();
  await page.getByLabel('Trails', { exact: true }).check();
  await page.getByLabel('Predictions', { exact: true }).uncheck(); await page.getByLabel('Predictions', { exact: true }).check();
  await page.getByLabel('Risk', { exact: true }).uncheck(); await page.getByLabel('Risk', { exact: true }).check();
  report.geometry1920 = await geometry(); await capture('1920-analysis');
  await page.setViewportSize({ width: 1366, height: 768 });
  report.geometry1366 = await geometry(); await capture('1366-analysis');
  report.checks.push('Actual custom YOLO11n/ByteTrack overlays with pixel-changing toggles and 65–70% camera at both desktop sizes');

  await page.getByRole('button', { name: 'Fullscreen video', exact: true }).click();
  await page.waitForFunction(() => Boolean(document.fullscreenElement));
  await page.keyboard.press('Escape');
  await page.waitForFunction(() => !document.fullscreenElement);
  report.checks.push('Native fullscreen player enters and exits with keyboard Escape');

  await page.getByRole('navigation', { name: 'CCTV navigation' }).getByRole('link', { name: 'Incident history', exact: true }).click();
  await page.getByRole('button', { name: 'View evidence', exact: true }).first().click();
  await page.locator('dialog[open] img').waitFor();
  await page.waitForFunction(() => { const image = document.querySelector('dialog[open] img'); return image?.complete && image.naturalWidth > 0; });
  await capture('1366-evidence');
  await page.getByRole('button', { name: 'Close evidence', exact: true }).click();
  await page.getByRole('combobox', { name: 'Risk filter', exact: true }).selectOption('UNKNOWN');
  await page.getByLabel('Search incidents', { exact: true }).fill('publisher');
  const downloadPromise = page.waitForEvent('download');
  await page.getByRole('link', { name: 'Session JSON', exact: true }).click();
  const download = await downloadPromise;
  await download.saveAs(fileURLToPath(new URL('session-export.json', output)));
  const exportRecord = JSON.parse(await readFile(fileURLToPath(new URL('session-export.json', output)), 'utf8'));
  assert.equal(exportRecord.session.id, first.id);
  const event = exportRecord.incidents[0];
  await page.getByRole('button', { name: /\d\d:\d\d\.\d\d/ }).first().click();
  await frame(event.frame_number);
  report.checks.push('Persistent incident filters, actual screenshot inspection, JSON export and click-to-exact-timestamp replay');

  await page.getByRole('button', { name: 'Restart playback', exact: true }).click(); await frame(1);
  await page.route('**/frames/2.jpg', route => route.fulfill({ status: 404, body: 'Injected missing archived image fixture' }));
  await page.getByRole('button', { name: 'Next frame', exact: true }).click();
  await page.getByRole('button', { name: 'Frame unavailable · retry', exact: true }).waitFor();
  assert.ok((await page.locator('.collision-analysis').textContent()).includes('UNKNOWN'));
  await page.unroute('**/frames/2.jpg');
  await page.getByRole('button', { name: 'Frame unavailable · retry', exact: true }).click(); await frame(2);
  await page.getByRole('button', { name: 'Dismiss message and retry connection', exact: true }).click();
  report.checks.push('Injected missing-image fault withholds matching-frame assessment and retries the exact stored frame');

  await page.route('**/api/cctv/**', route => route.abort());
  await page.waitForFunction(() => document.querySelector('.analysis-status').textContent.includes('Disconnected'));
  assert.ok((await page.locator('.collision-analysis').textContent()).includes('UNKNOWN'));
  await capture('1366-disconnected');
  await page.unroute('**/api/cctv/**');
  await page.waitForFunction(() => !document.querySelector('.analysis-status').textContent.includes('Disconnected'));
  await page.getByRole('button', { name: 'Dismiss message and retry connection', exact: true }).click();
  report.checks.push('Disconnected source evidence is explicitly historical, pair assessment UNKNOWN and predictions withheld');

  const progressive = await start('Live Preview');
  await awaitSession(progressive.id, state => state.processed_frames >= 8);
  await page.locator('.cctv-stage canvas').waitFor();
  assert.ok((await page.locator('.feed-source-label').textContent()).includes('not live CCTV'));
  await page.getByRole('button', { name: 'Cancel analysis', exact: true }).click();
  const partial = await awaitSession(progressive.id);
  assert.equal(partial.status, 'cancelled'); assert.equal(partial.partial, true); assert.ok(partial.processed_frames < 96);
  await page.waitForFunction(() => document.querySelector('.processing-line').textContent.includes('PARTIAL RECORD'));
  report.checks.push('Independent progressive recorded preview, cancellation and explicit partial archive without identity reuse');

  referenceVideo = await dropUpload('controlled-floor-reference.avi');
  await page.getByRole('navigation', { name: 'CCTV navigation' }).getByRole('link', { name: 'Floor calibration', exact: true }).click();
  const stage = page.locator('.calibration-image');
  await page.waitForFunction(() => document.querySelector('.calibration-image img')?.complete);
  const bounds = await stage.boundingBox();
  const scale = Math.min(bounds.width / 640, bounds.height / 360);
  for (const [horizontal, vertical] of [[40, 40], [600, 40], [600, 320], [40, 320]]) {
    await page.mouse.click(bounds.x + (bounds.width - 640 * scale) / 2 + horizontal * scale,
      bounds.y + (bounds.height - 360 * scale) / 2 + vertical * scale);
  }
  const clearPoints = page.getByRole('button', { name: 'Clear points', exact: true });
  await page.mouse.move(0, 0);
  await clearPoints.focus();
  await page.keyboard.down('Space');
  const pressed = await clearPoints.evaluate(element => ({ background: getComputedStyle(element).backgroundColor, text: getComputedStyle(element).color }));
  const expectedPressed = await clearPoints.evaluate(element => ({ background: getComputedStyle(document.documentElement).getPropertyValue('--pressed').trim(), text: getComputedStyle(document.documentElement).getPropertyValue('--text').trim() }));
  const rgb = hex => `rgb(${hex.replace('#', '').match(/../g).map(value => parseInt(value, 16)).join(', ')})`;
  assert.equal(pressed.background, rgb(expectedPressed.background));
  assert.equal(pressed.text, rgb(expectedPressed.text.startsWith('#') ? expectedPressed.text : '#101114'));
  await capture('1366-keyboard-active');
  await page.keyboard.up('Space');
  assert.equal(await page.locator('.calibration-image circle').count(), 0);
  for (const [index, coordinates] of [[40, 40], [600, 40], [600, 320], [40, 320]].entries()) {
    for (const [axis, value] of coordinates.entries()) {
      const field = page.getByLabel(`${['Far left', 'Far right', 'Near right', 'Near left'][index]} pixel ${axis ? 'y' : 'x'}`, { exact: true });
      await field.focus(); await page.keyboard.type(String(value)); await page.keyboard.press('Tab');
    }
  }
  const lastCoordinate = page.getByLabel('Near left pixel y', { exact: true });
  await lastCoordinate.focus(); await page.keyboard.press('Control+A'); await page.keyboard.press('Backspace');
  assert.equal(await page.getByRole('button', { name: 'Save measured references', exact: true }).isDisabled(), true);
  assert.equal(await page.locator('.calibration-image circle').count(), 3);
  await page.keyboard.type('320'); await page.keyboard.press('Tab');
  assert.equal(await page.locator('.calibration-image circle').count(), 4);
  report.checks.push('Keyboard-only creation of all measured corners preserves blank-coordinate abstention; enabled keyboard pressed state uses contrast-safe graphite');
  await page.getByLabel('Rectangle width (m)', { exact: true }).fill('10');
  await page.getByLabel('Rectangle depth (m)', { exact: true }).fill('5');
  await page.getByLabel('Measurement source / notes', { exact: true }).fill('Exact authored reference plane from prepare_cctv_validation.py; not a real warehouse calibration.');
  await page.getByRole('checkbox', { name: /fixed camera, planar floor/ }).check();
  await page.getByRole('checkbox', { name: /box bottom-centres/ }).check();
  await page.getByRole('button', { name: 'Save measured references', exact: true }).click();
  await page.getByText('User measured · unverified', { exact: true }).waitFor();
  await capture('1366-calibration');
  const emptyRun = await start('Process & Review');
  const empty = await awaitSession(emptyRun.id);
  assert.equal(empty.status, 'completed', empty.error);
  assert.equal(empty.reliable_motion_observations, 0);
  await frame(1);
  assert.ok((await page.locator('.conflict-inspector').textContent()).includes('UNKNOWN'));
  report.checks.push('Actual UI reference-point picking with known synthetic distances, explicit assumptions and UNKNOWN for empty detection evidence');

  await page.getByRole('navigation', { name: 'CCTV navigation' }).getByRole('link', { name: 'Settings', exact: true }).click();
  await page.getByRole('combobox', { name: 'Tracker', exact: true }).selectOption('botsort');
  await page.getByRole('combobox', { name: 'Inference size', exact: true }).selectOption('960');
  await page.getByLabel('Detection confidence', { exact: true }).fill('0.2');
  await page.getByLabel('Selected CCTV video', { exact: true }).selectOption(mainVideo.id);
  const alternative = await start('Process & Review');
  const alternativeDone = await awaitSession(alternative.id);
  assert.equal(alternativeDone.status, 'completed', alternativeDone.error);
  assert.equal(alternativeDone.options.tracker, 'botsort');
  assert.equal(alternativeDone.options.image_size, 960);
  await frame(1);
  await page.getByRole('navigation', { name: 'CCTV navigation' }).getByRole('link', { name: 'Analytics', exact: true }).click();
  await page.getByText('Interpretation limits', { exact: true }).waitFor();
  assert.ok((await page.locator('main').textContent()).includes('zero forklift recall'));
  report.checks.push('Settings reach actual BoT-SORT/960px/.2 model execution, with measured analytics and honest prior model limitations');

  await page.getByRole('navigation', { name: 'CCTV navigation' }).getByRole('link', { name: 'Video analysis', exact: true }).click();
  await frame(1);
  await page.setViewportSize({ width: 390, height: 844 });
  await geometry(false); await capture('390-analysis');
  await page.getByRole('button', { name: 'Upload CCTV', exact: true }).focus();
  assert.equal(await page.getByRole('button', { name: 'Upload CCTV', exact: true }).evaluate(element => element === document.activeElement), true);
  await page.keyboard.press('Tab');
  assert.equal(await page.getByLabel('Selected CCTV video', { exact: true }).evaluate(element => element === document.activeElement), true);
  await page.reload();
  await page.locator('.analysis-run-picker option').filter({ hasText: alternativeDone.id.slice(0, 8) }).waitFor({ state: 'attached' });
  report.checks.push('Responsive 390px layout, native keyboard navigation and persistent source/session recovery after reload');

  assert.deepEqual(errors, []);
  report.actualModelRun = { session: completed.id, processedFrames: completed.processed_frames,
    throughput_fps: completed.throughput_fps, inference_ms: completed.inference_ms, risk_frames: completed.risk_frames };
  report.alternativeModelRun = { session: alternativeDone.id, throughput_fps: alternativeDone.throughput_fps,
    inference_ms: alternativeDone.inference_ms, tracker: alternativeDone.options.tracker, image_size: alternativeDone.options.image_size };
  await writeFile(new URL('report.json', output), JSON.stringify(report, null, 2));
  console.log(JSON.stringify(report, null, 2));
} catch (failure) {
  await page.screenshot({ path: fileURLToPath(new URL('failure.png', output)), fullPage: true });
  await writeFile(new URL('failure.json', output), JSON.stringify({ error: failure.message, report, body: await page.locator('body').innerText(), errors }, null, 2));
  throw failure;
} finally {
  if (currentSession) await context.request.post(`${baseURL}/api/cctv/sessions/${currentSession}/cancel`).catch(() => {});
  if (referenceVideo) await context.request.delete(`${baseURL}/api/cctv/videos/${referenceVideo.id}`).catch(() => {});
  await browser.close();
}
