// Visual review: scroll each <section id> of a page into view (so lazy modules mount), wait, and screenshot it.
// usage: node tests/e2e/review.mjs PAGE OUTDIR [width] [height] [--dark] [--only=id1,id2]
import { chromium } from 'playwright';
import { mkdirSync } from 'node:fs';
import { browserPath, startServer } from './shot.mjs';

const [page_, outDir, w = '1440', h = '900', ...flags] = process.argv.slice(2);
mkdirSync(outDir, { recursive: true });
const port = 4800 + Math.floor(Math.random() * 400);
const srv = await startServer(port);
const browser = await chromium.launch({ executablePath: browserPath() });
const page = await browser.newPage({ viewport: { width: +w, height: +h }, colorScheme: flags.includes('--dark') ? 'dark' : 'light', reducedMotion: 'reduce' });
const errs = [];
page.on('console', (m) => { if (m.type() === 'error') errs.push(m.text()); });
page.on('pageerror', (e) => errs.push(`pageerror: ${e.message}`));
await page.goto(`http://localhost:${port}/${page_}`, { waitUntil: 'networkidle' });
const only = flags.find((f) => f.startsWith('--only='))?.slice(7).split(',');
const ids = only ?? await page.$$eval('main section[id]', (s) => s.map((x) => x.id));
for (const id of ids) {
  const loc = page.locator(`#${id}`);
  await loc.scrollIntoViewIfNeeded();
  await page.waitForTimeout(1800);
  await loc.screenshot({ path: `${outDir}/${page_.replace('.html', '')}-${id}.png` });
}
console.log(errs.length ? `console errors:\n${errs.join('\n')}` : 'no console errors');
await browser.close(); srv.kill();
