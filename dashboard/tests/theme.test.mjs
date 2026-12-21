import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import vm from 'node:vm';

const bootstrap = await readFile(new URL('../public/assets/brand/theme-init.js', import.meta.url), 'utf8');

/** Execute the actual blocking bootstrap against a minimal DOM, before any React or CSS work. */
function initialTheme(saved, dark, blocked = false) {
  const root = { dataset: {}, style: {} };
  const metadata = {};
  vm.runInNewContext(bootstrap, { document: { documentElement: root, querySelector: () => metadata },
    localStorage: { getItem: () => { if (blocked) throw new Error('Privacy restriction'); return saved; } },
    window: { matchMedia: () => ({ matches: dark }) } });
  return { theme: root.dataset.theme, scheme: root.style.colorScheme, background: root.style.backgroundColor, metadata: metadata.content };
}

test('theme bootstrap honors saved preference before first paint, without requiring React', () => {
  assert.deepEqual(initialTheme('light', true), { theme: 'light', scheme: 'light', background: '#F5F5F2', metadata: '#F5F5F2' });
  assert.deepEqual(initialTheme('dark', false), { theme: 'dark', scheme: 'dark', background: '#101114', metadata: '#101114' });
});

test('first visit and restricted storage respect OS preference without crashing', () => {
  assert.equal(initialTheme(null, true).theme, 'dark');
  assert.equal(initialTheme(null, false).theme, 'light');
  assert.equal(initialTheme('invalid', true).theme, 'dark');
  assert.equal(initialTheme(null, true, true).theme, 'dark');
});

test('supplied logo and web artwork remain byte-identical to the integration manifest', async () => {
  const directory = new URL('../public/assets/brand/', import.meta.url);
  const manifest = JSON.parse(await readFile(new URL('asset-manifest.json', directory), 'utf8'));
  for (const asset of manifest.assets) {
    const bytes = await readFile(new URL(asset.path, directory));
    assert.equal(createHash('sha256').update(bytes).digest('hex'), asset.sha256, asset.path);
  }
  const appManifest = JSON.parse(await readFile(new URL('web/site.webmanifest', directory), 'utf8'));
  assert.equal(appManifest.name, 'ForkSight AI');
  assert.equal(appManifest.icons.length, 3);
});

/** Calculate WCAG relative luminance from an opaque six-digit sRGB token. */
function luminance(hex) {
  const channels = hex.match(/[a-f\d]{2}/gi).map(channel => parseInt(channel, 16) / 255)
    .map(channel => channel <= .04045 ? channel / 12.92 : ((channel + .055) / 1.055) ** 2.4);
  return channels[0] * .2126 + channels[1] * .7152 + channels[2] * .0722;
}

test('semantic text, primary action and risk tokens meet normal-text contrast in both themes', async () => {
  const css = await readFile(new URL('../src/theme.css', import.meta.url), 'utf8');
  const blocks = [css.split(':root[data-theme="dark"]')[0], css.split(':root[data-theme="dark"]')[1].split('}')[0]];
  let tokens = {};
  for (const block of blocks) {
    tokens = { ...tokens, ...Object.fromEntries([...block.matchAll(/--([\w-]+):\s*([^;]+);/g)].map(match => [match[1], match[2].trim()])) };
    const resolve = name => tokens[name].startsWith('var(') ? resolve(tokens[name].slice(6, -1)) : tokens[name];
    for (const [foreground, background] of [['text', 'surface'], ['secondary', 'surface'], ['secondary', 'background'], ['secondary', 'subtle'],
      ['primary-text', 'primary'], ['primary-text', 'primary-hover'], ['primary-text', 'primary-active'],
      ...['low', 'caution', 'high', 'unknown'].map(level => [`${level}-text`, `${level}-bg`])]) {
      const values = [luminance(resolve(foreground)), luminance(resolve(background))].sort((first, second) => second - first);
      const contrast = (values[0] + .05) / (values[1] + .05);
      assert.ok(contrast >= 4.5, `${foreground}/${background}: ${contrast.toFixed(2)}:1`);
    }
  }
});
