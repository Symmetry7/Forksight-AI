import assert from 'node:assert/strict';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';

const origin = process.env.FACTORYSHIELD_URL || 'http://127.0.0.1:8020';
const output = new URL('../../outputs/demonstrations/dashboard-capture-2026-12-26/', import.meta.url);
await mkdir(output, { recursive: true });
const browser = await chromium.launch({ channel: 'msedge', headless: true });
const context = await browser.newContext({ viewport: { width: 1920, height: 1080 }, colorScheme: 'dark',
  recordVideo: { dir: fileURLToPath(output), size: { width: 1920, height: 1080 } } });
const page = await context.newPage();
const errors = [];
page.on('pageerror', error => errors.push(error.message));
const library = await (await context.request.get(`${origin}/api/cctv/library`)).json();
const session = library.sessions.find(item => item.status === 'completed' && item.total_frames === 1800);
assert.ok(session, 'A complete real-camera analysis must exist before recording.');
await page.addInitScript(selection => {
  localStorage.setItem('factoryshield.cctv.selection', JSON.stringify(selection));
  localStorage.setItem('forksight.theme', 'dark');
}, { videoId: session.video_id, sessionId: session.id });
await page.goto(origin);
await page.waitForFunction(() => document.querySelector('.cctv-stage canvas')?.dataset.frameNumber);
let chosen = 1050;
for (const number of [900, 1050, 1200, 1350]) {
  const payload = await (await context.request.get(`${origin}/api/cctv/sessions/${session.id}/frames/${number}`)).json();
  if (payload.counts.visible_assets && payload.counts.visible_workers) { chosen = number; break; }
}
await page.getByRole('slider', { name: 'Video timeline', exact: true }).fill(String(chosen));
await page.waitForFunction(number => document.querySelector('.cctv-stage canvas')?.dataset.frameNumber === String(number), chosen);
await page.getByRole('button', { name: 'Play video', exact: true }).click();
await page.waitForTimeout(6000);
await page.getByRole('button', { name: 'Pause video', exact: true }).click();
const workerInvestigation = page.locator('.industrial-panel').getByText('Worker investigation', { exact: true });
if (await workerInvestigation.count()) await workerInvestigation.click();
await page.screenshot({ path: fileURLToPath(new URL('industrial-investigation.png', output)), fullPage: true });
await page.waitForTimeout(2000);
await page.getByRole('navigation', { name: 'CCTV navigation' }).getByRole('link', { name: 'Incident history', exact: true }).click();
await page.waitForTimeout(3000);
await page.getByRole('navigation', { name: 'CCTV navigation' }).getByRole('link', { name: 'Analytics', exact: true }).click();
await page.waitForTimeout(3000);
await page.getByRole('navigation', { name: 'CCTV navigation' }).getByRole('link', { name: 'Settings', exact: true }).click();
await page.getByRole('heading', { name: 'Measured hazard zones', exact: true }).waitFor();
await page.getByLabel('Zone configuration JSON').fill('[null]');
await page.getByRole('button', { name: 'Apply zones to new analyses', exact: true }).click();
await page.getByRole('alert').filter({ hasText: 'Each zone needs' }).waitFor();
await page.getByLabel('Zone configuration JSON').fill('[]');
await page.getByRole('button', { name: 'Apply zones to new analyses', exact: true }).click();
assert.equal(await page.getByRole('alert').filter({ hasText: 'Each zone needs' }).count(), 0);
await page.screenshot({ path: fileURLToPath(new URL('industrial-settings.png', output)), fullPage: true });
await page.waitForTimeout(2000);
assert.deepEqual(errors, []);
const video = page.video();
await context.close();
const recording = await video.path();
const logoPage = await browser.newPage({ viewport: { width: 300, height: 52 }, deviceScaleFactor: 1 });
const svg = await readFile(new URL('../public/assets/brand/logos/ForkSight-AI-Horizontal-On-Dark.svg', import.meta.url), 'utf8');
await logoPage.setContent(`<body style="margin:0;background:transparent">${svg}</body><style>svg{width:300px;height:52px;display:block}</style>`);
await logoPage.screenshot({ path: fileURLToPath(new URL('logo.png', output)), omitBackground: true });
await browser.close();
await writeFile(new URL('capture-report.json', output), JSON.stringify({ recording, session: session.id,
  selectedFrame: chosen, errors, source: 'Actual working application; existing real-camera archive; no fixture results or invented risks.' }, null, 2));
console.log(JSON.stringify({ recording, session: session.id, pageErrors: errors }));
