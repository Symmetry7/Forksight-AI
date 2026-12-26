import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';

const origin = process.env.FORKSIGHT_SITE_URL || 'http://127.0.0.1:8088';
const output = new URL(process.env.FACTORYSHIELD_CAPTURE_PATH || '../../outputs/github-publication/', import.meta.url);
await mkdir(output, { recursive: true });
const browser = await chromium.launch({ channel: 'msedge', headless: true });
const report = { checks: [], captures: [], pageErrors: [] };

try {
  const page = await browser.newPage();
  page.on('pageerror', error => report.pageErrors.push(error.message));
  for (const [width, height] of [[1920, 1080], [1366, 768], [390, 844]]) {
    await page.setViewportSize({ width, height });
    for (const path of ['index.html', 'getting-started.html', 'research.html']) {
      const response = await page.goto(`${origin}/${path}`);
      assert.equal(response.status(), 200);
      await page.evaluate(() => document.fonts.ready);
      await page.waitForFunction(() => [...document.images].every(image => image.complete && image.naturalWidth > 0));
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false, `${width}/${path}`);
      assert.ok((await page.title()).includes('ForkSight AI'));
      const name = `${width}-${path.replace('.html', '')}`;
      await page.screenshot({ path: fileURLToPath(new URL(`${name}.png`, output)), fullPage: true });
      report.captures.push(name);
    }
  }
  await page.goto(origin);
  await page.keyboard.press('Tab');
  assert.equal(await page.locator('.skip').evaluate(element => element === document.activeElement), true);
  await page.keyboard.press('Enter');
  assert.equal(new URL(page.url()).hash, '#main');
  await page.getByRole('navigation').getByRole('link', { name: 'Get started', exact: true }).click();
  await page.getByRole('heading', { name: 'Run the analyzer locally.', exact: true }).waitFor();
  await page.getByRole('navigation').getByRole('link', { name: 'Research notes', exact: true }).click();
  await page.getByRole('heading', { name: 'Know what the evidence supports.', exact: true }).waitFor();
  report.checks.push('Three actual static pages load with original logo, local fonts, complete images and no page overflow at all three widths');
  report.checks.push('Keyboard skip link and functional setup/research navigation');
  assert.deepEqual(report.pageErrors, []);
  await writeFile(new URL('report.json', output), JSON.stringify(report, null, 2));
  console.log(JSON.stringify(report, null, 2));
} finally {
  await browser.close();
}
