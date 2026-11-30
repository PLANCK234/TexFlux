// Screenshot helper for visual review: node tests/e2e/shot.mjs URLPATH OUT.png [width] [height] [--full] [--dark] [--scroll=#id] [--wait=ms]
// Serves ./dist on a free port, prints console errors and failed requests.
import { chromium } from 'playwright';
import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { join } from 'node:path';

export function browserPath() {
  if (process.env.PW_CHROMIUM) return process.env.PW_CHROMIUM;
  const local = join(process.env.LOCALAPPDATA || '', 'ms-playwright', 'chromium-1248', 'chrome-win64', 'chrome.exe');
  return existsSync(local) ? local : undefined; // undefined -> Playwright's own browser (CI)
}
export async function startServer(port, base = '/') {
  const p = spawn(process.execPath, ['scripts/serve.mjs', 'dist', String(port), base], { stdio: ['ignore', 'pipe', 'inherit'] });
  await new Promise((res) => p.stdout.once('data', res));
  return p;
}

if (process.argv[1] && import.meta.url === `file:///${process.argv[1].replace(/\\/g, '/')}`) {
  const [path, out, w = '1440', h = '900', ...flags] = process.argv.slice(2);
  const port = 4300 + Math.floor(Math.random() * 500);
  const srv = await startServer(port);
  const browser = await chromium.launch({ executablePath: browserPath() });
  const page = await browser.newPage({ viewport: { width: +w, height: +h }, colorScheme: flags.includes('--dark') ? 'dark' : 'light' });
  page.on('console', (m) => { if (m.type() === 'error' || m.type() === 'warning') console.log(`[console.${m.type()}]`, m.text()); });
  page.on('pageerror', (e) => console.log('[pageerror]', e.message));
  page.on('requestfailed', (r) => console.log('[requestfailed]', r.url()));
  page.on('response', (r) => { if (r.status() >= 400) console.log('[http]', r.status(), r.url()); });
  await page.goto(`http://localhost:${port}/${path}`, { waitUntil: 'networkidle' });
  const scroll = flags.find((f) => f.startsWith('--scroll='));
  if (scroll) { await page.locator(scroll.slice(9)).scrollIntoViewIfNeeded(); await page.evaluate((s) => document.querySelector(s).scrollIntoView({ block: 'start' }), scroll.slice(9)); }
  const wait = flags.find((f) => f.startsWith('--wait='));
  await page.waitForTimeout(wait ? +wait.slice(7) : 1500);
  await page.screenshot({ path: out, fullPage: flags.includes('--full') });
  await browser.close(); srv.kill();
  console.log('saved', out);
}
