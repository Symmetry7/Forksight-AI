import assert from 'node:assert/strict';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';

const origin = process.env.FACTORYSHIELD_URL || 'http://127.0.0.1:8000';
const output = new URL(process.env.FACTORYSHIELD_CAPTURE_PATH || '../../outputs/forksight-rebrand/', import.meta.url);
await mkdir(output, { recursive: true });
const browser = await chromium.launch({ channel: 'msedge', headless: true });
const context = await browser.newContext({ viewport: { width: 1366, height: 768 }, colorScheme: 'light' });
const page = await context.newPage();
const errors = [];
const report = { checks: [], screenshots: [], pageErrors: errors, mutations: [] };
page.on('pageerror', error => errors.push(error.message));
page.on('request', request => { if (request.url().includes('/api/') && request.method() !== 'GET') report.mutations.push(request.method() + ' ' + request.url()); });

/** Read real archived jobs without creating, restarting or cancelling the user's active analysis. */
async function library() { return (await context.request.get(`${origin}/api/cctv/library`)).json(); }

/** Select a registered analysis through its actual native controls and wait for its matching evidence. */
async function selectSession(session) {
  await page.getByRole('link', { name: 'Video analysis', exact: true }).click();
  await page.getByLabel('Selected CCTV video', { exact: true }).selectOption(session.video_id);
  await page.locator('#analysis-session').selectOption(session.id);
  await page.waitForFunction(identifier => document.querySelector('.cctv-stage canvas')?.dataset.frameNumber
    && document.querySelector('#analysis-session')?.value === identifier
    && document.querySelector('.conflict-inspector .section-title span')?.textContent.startsWith('Frame '), session.id);
}

/** Wait for the image and inspector to name the same committed frame, not merely the requested slider value. */
async function seek(number) {
  await page.getByRole('slider', { name: 'Video timeline', exact: true }).fill(String(number));
  await page.waitForFunction(number => document.querySelector('.cctv-stage canvas')?.dataset.frameNumber === String(number)
    && document.querySelector('.conflict-inspector .section-title span')?.textContent === `Frame ${number}`, number);
}

/** Capture the real application and verify no horizontal page overflow at the requested size. */
async function capture(name, width, height) {
  await page.setViewportSize({ width, height });
  await page.evaluate(() => scrollTo(0, 0));
  await page.waitForFunction(() => [...document.querySelectorAll('.brand-lockup img')].every(image => image.complete && image.naturalWidth > 0));
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false);
  await page.screenshot({ path: fileURLToPath(new URL(`${name}.png`, output)), fullPage: false });
  await page.screenshot({ path: fileURLToPath(new URL(`${name}-full.png`, output)), fullPage: true });
  report.screenshots.push(name);
}

try {
  await page.goto(`${origin}/?workspace=cctv#settings`);
  await page.getByRole('heading', { name: 'New analysis settings', exact: true }).waitFor();
  assert.equal(await page.locator('.cctv-app').count(), 1);
  assert.equal(await page.evaluate(() => document.documentElement.dataset.theme), 'light');
  await page.getByRole('button', { name: 'Open analysis settings', exact: true }).click();
  assert.equal(await page.locator('.settings-form').count(), 0);
  assert.equal(new URL(page.url()).searchParams.get('workspace'), 'cctv');
  await page.reload();
  await page.getByRole('heading', { name: 'New analysis settings', exact: true }).waitFor();
  report.checks.push('CCTV Settings from header, navigation and reload remain in the current app, including workspace=cctv');

  const sources = await library();
  const completed = sources.sessions.find(session => session.id === '85f024392de34e808a6681af02f6c469')
    || sources.sessions.find(session => session.status === 'completed' && session.processed_frames > 20);
  assert.ok(completed, 'A completed stored video is required; this test never starts inference');
  await selectSession(completed); await seek(1);
  await page.route('**/frames/*', async route => { await new Promise(resolve => setTimeout(resolve, 150)); await route.continue(); });
  await page.evaluate(() => {
    window.playbackEvidence = [];
    window.sampleEvidence = true;
    const sample = () => {
      if (!window.sampleEvidence) return;
      window.playbackEvidence.push({ frame: document.querySelector('.cctv-stage canvas')?.dataset.frameNumber,
        inspector: document.querySelector('.conflict-inspector .section-title span')?.textContent,
        reason: document.querySelector('.evidence-quality')?.textContent,
        panelTop: document.querySelector('.collision-analysis')?.getBoundingClientRect().top });
      requestAnimationFrame(sample);
    };
    requestAnimationFrame(sample);
  });
  await page.getByRole('button', { name: 'Play video', exact: true }).click();
  await page.waitForTimeout(1800);
  await page.getByRole('button', { name: 'Switch to dark theme', exact: true }).click();
  assert.equal(await page.getByRole('button', { name: 'Pause video', exact: true }).count(), 1);
  await page.waitForTimeout(600);
  await page.getByRole('button', { name: 'Pause video', exact: true }).click();
  const samples = await page.evaluate(() => { window.sampleEvidence = false; return window.playbackEvidence; });
  assert.ok(new Set(samples.map(sample => sample.frame)).size > 3);
  assert.ok(samples.every(sample => sample.inspector === `Frame ${sample.frame}`), 'Displayed image and inspector must match');
  assert.ok(samples.every(sample => !/loading|withheld/i.test(sample.reason)), 'Normal buffering must not reset a valid displayed assessment');
  const tops = samples.map(sample => sample.panelTop);
  assert.ok(Math.max(...tops) - Math.min(...tops) < 1, 'Assessment must not jump when object counts change');
  report.playback = { samples: samples.length, distinctFrames: new Set(samples.map(sample => sample.frame)).size, assessmentMovementPx: Math.max(...tops) - Math.min(...tops) };
  await page.unrouteAll({ behavior: 'wait' });
  report.checks.push('Delayed replay retains frame-matched assessment without per-frame loading/UNKNOWN flicker, panel jumps or theme-induced playback reset');

  await seek(1);
  await page.route('**/frames/2.jpg', route => route.fulfill({ status: 404, body: 'Explicit missing-image test fixture' }));
  await page.getByRole('button', { name: 'Next frame', exact: true }).click();
  await page.getByRole('button', { name: 'Frame unavailable · retry', exact: true }).waitFor();
  assert.ok((await page.locator('.evidence-quality').textContent()).includes('unavailable'));
  assert.ok((await page.locator('.collision-analysis').textContent()).includes('UNKNOWN'));
  await page.unroute('**/frames/2.jpg');
  await seek(1);
  await page.getByRole('button', { name: 'Frame unavailable · retry', exact: true }).waitFor({ state: 'hidden' });
  report.checks.push('Missing visual evidence still withholds assessment; returning to a valid cached frame clears the error');
  if (await page.getByRole('button', { name: 'Dismiss message and retry connection', exact: true }).count()) await page.getByRole('button', { name: 'Dismiss message and retry connection', exact: true }).click();

  for (const theme of ['light', 'dark']) {
    if (await page.evaluate(() => document.documentElement.dataset.theme) !== theme) await page.getByRole('button', { name: `Switch to ${theme} theme`, exact: true }).click();
    assert.ok((await page.locator('.brand-wordmark').getAttribute('src')).endsWith(`On-${theme === 'dark' ? 'Dark' : 'Light'}.svg`));
    for (const [width, height] of [[1920, 1080], [1366, 768], [390, 844]]) await capture(`${theme}-${width}`, width, height);
    for (const [label, slug] of [['Video library', 'library'], ['Incident history', 'incidents'], ['Analytics', 'analytics'], ['Floor calibration', 'calibration']]) {
      await page.getByRole('navigation', { name: 'CCTV navigation' }).getByRole('link', { name: label, exact: true }).click();
      await capture(`${theme}-${slug}`, 1366, 768);
      assert.ok(!(await page.locator('body').innerText()).includes('FactoryShield'));
      if (slug === 'calibration') {
        const disabledColor = await page.getByRole('button', { name: 'Save measured references', exact: true }).evaluate(element => getComputedStyle(element).color);
        const secondaryColor = await page.locator('.reference-form p').first().evaluate(element => getComputedStyle(element).color);
        assert.equal(disabledColor, secondaryColor, 'Disabled primary action must use readable secondary text, not ink on graphite');
      }
      if (slug === 'incidents') {
        await page.getByRole('button', { name: 'View evidence', exact: true }).first().click();
        await page.waitForFunction(() => { const image = document.querySelector('dialog[open] img'); return image?.complete && image.naturalWidth > 0; });
        await capture(`${theme}-evidence`, 1366, 768);
        await page.getByRole('button', { name: 'Close evidence', exact: true }).click();
      }
    }
    await page.getByRole('button', { name: 'Open analysis settings', exact: true }).click();
    await capture(`${theme}-settings`, 1366, 768);
    await page.reload();
    await page.getByRole('heading', { name: 'New analysis settings', exact: true }).waitFor();
    assert.equal(await page.evaluate(() => document.documentElement.dataset.theme), theme);
    assert.equal(await page.title(), 'ForkSight AI · CCTV investigation');
    assert.ok(!(await page.locator('body').innerText()).includes('FactoryShield'));
    await selectSession(completed); await seek(1);
  }
  report.checks.push('Light/dark correct supplied logos, persistent preference, Settings consistency and desktop/mobile captures');

  const manifestURL = await page.locator('link[rel="manifest"]').getAttribute('href');
  const manifest = await (await context.request.get(origin + manifestURL)).json();
  assert.equal(manifest.name, 'ForkSight AI');
  for (const path of ['/assets/brand/web/favicon.svg', '/assets/brand/web/favicon.ico', '/assets/brand/web/apple-touch-icon.png', '/assets/brand/web/icon-192.png', '/assets/brand/web/icon-512.png', '/assets/brand/web/maskable-512.png', '/assets/brand/social/ForkSight-AI-Link-Preview-Light.png']) assert.equal((await context.request.get(origin + path)).status(), 200, path);
  for (const theme of ['light', 'dark']) {
    const fresh = await browser.newContext({ colorScheme: theme });
    const probe = await fresh.newPage();
    await probe.goto(origin);
    assert.equal(await probe.evaluate(() => document.documentElement.dataset.theme), theme);
    await fresh.close();
  }
  report.checks.push('First-visit OS theme, exact favicon/app/social assets and web manifest are served locally');
  const simulation = await context.newPage();
  await simulation.goto(`${origin}/?workspace=simulation#monitor`);
  await simulation.getByRole('navigation', { name: 'Main navigation' }).waitFor();
  assert.equal(await simulation.title(), 'ForkSight AI · Simulation and calibration');
  for (const theme of ['dark', 'light']) {
    if (await simulation.evaluate(() => document.documentElement.dataset.theme) !== theme) await simulation.getByRole('button', { name: `Switch to ${theme} theme`, exact: true }).click();
    assert.ok(!(await simulation.locator('body').innerText()).includes('FactoryShield'));
    assert.equal(await simulation.evaluate(() => document.documentElement.scrollWidth > innerWidth), false);
    await simulation.screenshot({ path: fileURLToPath(new URL(`${theme}-simulation.png`, output)), fullPage: true });
  }
  await simulation.close();
  report.checks.push('Library, history, evidence dialog, analytics, calibration and separate simulation lab retain both themes and current branding');
  assert.deepEqual(report.mutations, []);
  assert.deepEqual(errors, []);
  await writeFile(new URL('theme-playback-report.json', output), JSON.stringify(report, null, 2));
  console.log(JSON.stringify(report, null, 2));
} finally {
  await browser.close();
}
