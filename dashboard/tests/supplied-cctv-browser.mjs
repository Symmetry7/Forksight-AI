import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';

const baseURL = process.env.FACTORYSHIELD_URL || 'http://127.0.0.1:8000';
const root = new URL('../../outputs/supplied-cctv-2026-12-22/', import.meta.url);
const output = new URL('browser/', root);
await mkdir(output, { recursive: true });
const browser = await chromium.launch({ channel: 'msedge', headless: true });
const context = await browser.newContext({ viewport: { width: 1920, height: 1080 }, acceptDownloads: true });
const page = await context.newPage();
const errors = [];
page.on('pageerror', error => errors.push(error.message));
const report = { disclosure: 'Actual uploaded supplied files; no floor measurements, no real object-level ground truth, all metric risks must remain UNKNOWN.', sources: [], pageErrors: errors };
let active;

try {
  await page.goto(baseURL);
  await page.getByLabel('Selected CCTV video', { exact: true }).waitFor();
  for (const source of ['sources/real/videos/0_te10.mp4', 'sources/real/videos/0_te11.mp4', 'sources/synthetic/CCTV_720p_no_text/clip_02.mp4']) {
    const previous = await page.getByLabel('Selected CCTV video', { exact: true }).inputValue();
    const uploaded = page.waitForResponse(response => response.url().includes('/api/cctv/videos?') && response.request().method() === 'POST');
    await page.getByLabel('Upload CCTV file', { exact: true }).setInputFiles(fileURLToPath(new URL(source, root)));
    assert.equal((await uploaded).status(), 201);
    const library = await (await context.request.get(`${baseURL}/api/cctv/library`)).json();
    const videoId = library.videos.find(video => video.name === source.split('/').at(-1) && video.id !== previous).id;
    await page.waitForFunction(identifier => document.querySelector('[aria-label="Selected CCTV video"]').value === identifier && !document.querySelector('.upload-progress'), videoId);
    const started = page.waitForResponse(response => response.url().endsWith('/api/cctv/sessions') && response.request().method() === 'POST');
    await page.getByRole('button', { name: 'Process & Review', exact: true }).click();
    assert.equal((await started).status(), 202);
    await page.waitForFunction(() => Boolean(document.querySelector('#analysis-session')?.value));
    active = await page.locator('#analysis-session').inputValue();
    let session;
    const deadline = Date.now() + 180000;
    do {
      session = await (await context.request.get(`${baseURL}/api/cctv/sessions/${active}`)).json();
      if (['completed', 'error', 'cancelled'].includes(session.status)) break;
      await new Promise(resolve => setTimeout(resolve, 300));
    } while (Date.now() < deadline);
    assert.equal(session.status, 'completed', session.error);
    assert.equal(session.video_id, videoId);
    assert.equal(session.calibration, null);
    assert.equal(session.risk_frames.UNKNOWN, session.total_frames);
    const frames = [];
    for (let number = 1; number <= session.total_frames; number++) {
      frames.push(await (await context.request.get(`${baseURL}/api/cctv/sessions/${active}/frames/${number}`)).json());
    }
    const counts = { pedestrian: 0, forklift: 0 };
    for (const frame of frames) for (const object of frame.objects) if (object.observed) counts[object.label]++;
    const selected = frames.find(frame => frame.objects.some(object => object.label === 'forklift' && object.observed)) || frames[Math.floor(frames.length / 2)];
    for (const width of [1920, 1366]) {
      await page.setViewportSize({ width, height: width === 1920 ? 1080 : 768 });
      await page.getByRole('slider', { name: 'Video timeline', exact: true }).fill(String(selected.frame_number));
      await page.waitForFunction(number => document.querySelector('.cctv-stage canvas')?.dataset.frameNumber === String(number), selected.frame_number);
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false);
      const name = `${source.includes('/real/') ? 'real' : 'synthetic'}-${source.split('/').at(-1).replace('.mp4', '')}-${width}.png`;
      await page.screenshot({ path: fileURLToPath(new URL(name, output)), fullPage: true });
    }
    const selectedBefore = await (await context.request.get(`${baseURL}/api/cctv/sessions/${active}/frames/${selected.frame_number}`)).json();
    await page.getByRole('button', { name: 'Restart playback', exact: true }).click();
    const selectedAfter = await (await context.request.get(`${baseURL}/api/cctv/sessions/${active}/frames/${selected.frame_number}`)).json();
    assert.deepEqual(selectedAfter.objects, selectedBefore.objects);
    report.sources.push({ source, videoId, session: active, processedFrames: session.processed_frames,
      throughput_fps: session.throughput_fps, latest_inference_ms: session.inference_ms,
      observed_track_samples: counts, risk_frames: session.risk_frames, inspected_frame: selected.frame_number });
    await writeFile(new URL('report.json', output), JSON.stringify(report, null, 2));
    console.log(JSON.stringify(report.sources.at(-1)));
  }
  assert.deepEqual(errors, []);
} finally {
  if (active) await context.request.post(`${baseURL}/api/cctv/sessions/${active}/cancel`).catch(() => {});
  await browser.close();
}
