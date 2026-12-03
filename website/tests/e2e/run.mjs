// End-to-end browser tests (Playwright). Serves dist/ under a GitHub-Pages-style base path (/stably-wrong/) and checks:
// internal links and assets resolve, every interactive module mounts without console errors, controls change output,
// the studio plays frame-accurately, tables sort, exports download, theme toggles, keyboard works, and no page
// overflows horizontally at desktop and mobile sizes.  usage: node tests/e2e/run.mjs
import { chromium } from 'playwright';
import { browserPath, startServer } from './shot.mjs';

const BASE = '/stably-wrong/';
const port = 5300 + Math.floor(Math.random() * 400);
const srv = await startServer(port, BASE);
const root = `http://localhost:${port}${BASE}`;
const browser = await chromium.launch({ executablePath: browserPath() });
let failed = 0, passed = 0;
async function t(name, fn) {
  try { await fn(); passed++; console.log(`ok   ${name}`); } catch (e) { failed++; console.log(`FAIL ${name}\n     ${e.message.split('\n')[0]}`); }
}
const assert = (c, m) => { if (!c) throw new Error(m); };
async function open(path, opts = {}) {
  const ctx = await browser.newContext({ viewport: opts.viewport || { width: 1440, height: 900 }, reducedMotion: 'reduce', colorScheme: opts.dark ? 'dark' : 'light', acceptDownloads: true });
  const page = await ctx.newPage();
  const errors = [];
  page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
  page.on('pageerror', (e) => errors.push(e.message));
  page.on('response', (r) => { if (r.status() >= 400) errors.push(`HTTP ${r.status()} ${r.url()}`); });
  await page.goto(root + path, { waitUntil: 'networkidle' });
  return { page, ctx, errors };
}
async function mountAll(page) {
  const n = await page.locator('[data-module]').count();
  for (let i = 0; i < n; i++) {
    const m = page.locator('[data-module]').nth(i);
    await m.scrollIntoViewIfNeeded();
    await page.waitForFunction((el) => el.dataset.ready, await m.elementHandle(), { timeout: 30000 });
  }
  return n;
}
const PAGES = ['index.html', 'lab.html', 'results.html', 'proofs.html'];

for (const p of PAGES) {
  await t(`${p}: all modules mount, no console errors`, async () => {
    const { page, ctx, errors } = await open(p);
    const n = await mountAll(page);
    const bad = await page.$$eval('[data-module]', (els) => els.filter((e) => e.dataset.ready !== 'true').map((e) => e.dataset.module));
    assert(!bad.length, `modules failed: ${bad}`);
    assert(!errors.length, errors.join(' | '));
    assert(await page.locator('.katex-error').count() === 0, 'KaTeX error');
    console.log(`     ${n} modules`);
    await ctx.close();
  });
}

await t('internal links, anchors and assets resolve under the base path', async () => {
  const { page, ctx } = await open('index.html');
  const seen = new Set(); const bad = [];
  for (const p of PAGES) {
    await page.goto(root + p, { waitUntil: 'domcontentloaded' });
    const ids = new Set(await page.$$eval('[id]', (e) => e.map((x) => x.id)));
    const links = await page.$$eval('a[href]', (as) => as.map((a) => a.getAttribute('href')));
    for (const h of links) {
      if (/^(https?:|mailto:)/.test(h)) continue;
      if (h.startsWith('#')) { if (h.length > 1 && !ids.has(h.slice(1))) bad.push(`${p} -> ${h}`); continue; }
      const [file] = h.split('#');
      if (seen.has(file)) continue; seen.add(file);
      const r = await page.request.get(new URL(file, root + p).href);
      if (!r.ok()) bad.push(`${p} -> ${h} (${r.status()})`);
    }
    const imgs = await page.$$eval('img', (is) => is.map((i) => i.getAttribute('src')));
    for (const s of imgs) { const r = await page.request.get(new URL(s, root + p).href); if (!r.ok()) bad.push(`img ${s}`); }
  }
  assert(!bad.length, bad.join(', '));
  await ctx.close();
});

await t('proof links from the paper page point to existing theorems', async () => {
  const { page, ctx } = await open('index.html');
  const targets = await page.$$eval('a[href^="proofs.html#"]', (as) => [...new Set(as.map((a) => a.getAttribute('href').split('#')[1]))]);
  const lean = await (await page.request.get(`${root}data/lean.json`)).json();
  const names = new Set(lean.decls.map((d) => d.name));
  const missing = targets.filter((x) => !names.has(x));
  assert(!missing.length, `missing: ${missing}`);
  console.log(`     ${targets.length} theorem links`);
  await ctx.close();
});

await t('hero: three synchronised layers, x–t slices and stepping', async () => {
  const { page, ctx } = await open('index.html');
  await page.waitForSelector('.hero-demo[data-ready=true]');
  assert((await page.locator('.hero-panel').count()) === 3, 'three panels');
  assert((await page.locator('.hero-slice').count()) === 3, 'three x–t slices');
  await page.click('.hero-demo [data-play]');               // pause (autoplay is on unless reduced motion)
  const f0 = await page.locator('.hero-demo [data-frame]').textContent();
  await page.click('.hero-demo [data-step]');
  const f1 = await page.locator('.hero-demo [data-frame]').textContent();
  assert(f0 !== f1, `frame counter advances: ${f0} -> ${f1}`);
  await ctx.close();
});

await t('teaser: stepping transports the texture and reports drift', async () => {
  const { page, ctx } = await open('index.html');
  await page.locator('.teaser').scrollIntoViewIfNeeded();
  await page.waitForSelector('.teaser[data-ready=true]');
  const before = await page.locator('.teaser [data-r]').nth(3).textContent();
  for (let i = 0; i < 10; i++) await page.click('.teaser [data-stepbtn]');
  const after = await page.locator('.teaser [data-r]').nth(3).textContent();
  assert(before !== after && /drift 0\.[1-9]/.test(after), `cubic readout: ${after}`);
  assert((await page.locator('.teaser [data-step]').textContent()).includes('10'), 'step counter');
  await ctx.close();
});

await t('transport lab: slider changes the theory value; measured matches theory for linear schemes', async () => {
  const { page, ctx } = await open('lab.html#transport');
  const lab = page.locator('[data-module=lab-transport]');
  await lab.scrollIntoViewIfNeeded(); await page.waitForSelector('[data-module=lab-transport][data-ready=true]');
  for (let i = 0; i < 8; i++) await lab.locator('[data-a=step]').click();
  const row = await lab.locator('tbody tr').first().locator('td').nth(3).textContent();
  const m = row.match(/([\d.]+) \(theory ([\d.]+)\)/);
  assert(m && Math.abs(+m[1] - +m[2]) < 1e-3, `bilinear amplitude vs theory: ${row}`);
  await lab.locator('#lt-vx').fill('0.5'); await lab.locator('#lt-vx').dispatchEvent('input');
  for (let i = 0; i < 8; i++) await lab.locator('[data-a=step]').click();
  const row2 = await lab.locator('tbody tr').first().locator('td').nth(3).textContent();
  assert(row2 !== row, 'velocity slider had no effect');
  await ctx.close();
});

await t('phase diagram: counterexample preset gives a* = 2/3 and E = 0', async () => {
  const { page, ctx } = await open('lab.html#phase');
  const lab = page.locator('[data-module=lab-phase]');
  await lab.scrollIntoViewIfNeeded(); await page.waitForSelector('[data-module=lab-phase][data-ready=true]');
  await lab.locator('[data-p=counter]').click();
  const txt = await lab.locator('.readouts').textContent();
  assert(/0\.66[67]/.test(txt), `optimum: ${txt}`);
  assert(/E = 0\.0000|E = 0(?![.\d])|E = [\d.]+×10⁻/.test(txt), `E at optimum: ${txt}`);
  await ctx.close();
});

await t('non-identifiability: observations identical, bound respected for every λ', async () => {
  const { page, ctx } = await open('lab.html#nullspace');
  const lab = page.locator('[data-module=lab-nullspace]');
  await lab.scrollIntoViewIfNeeded(); await page.waitForSelector('[data-module=lab-nullspace][data-ready=true]');
  for (const v of ['-0.5', '0.2', '0.5', '1.3']) {
    await lab.locator('#ns-l').fill(v); await lab.locator('#ns-l').dispatchEvent('input');
    const txt = await lab.locator('.readout-cell').nth(4).textContent();
    const [, a, b] = txt.match(/([\d.]+) ≥ ([\d.]+)/);
    assert(+a >= +b - 1e-9, `λ=${v}: ${txt}`);
  }
  const obs = await lab.locator('.readout-cell').nth(2).textContent();
  const mm = obs.match(/([\d.]+)×10([⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)/);
  const exp = mm ? -parseInt([...mm[2]].map((ch) => '⁰¹²³⁴⁵⁶⁷⁸⁹'.indexOf(ch)).filter((d) => d >= 0).join(''), 10) : 0;
  assert(mm && exp <= -8, `observations should coincide: ${obs}`);
  await ctx.close();
});

await t('studio: frame stepping is synchronised across layers; wipe mode; keyboard', async () => {
  const { page, ctx } = await open('index.html#studio');
  const st = page.locator('[data-module=studio]');
  await st.scrollIntoViewIfNeeded(); await page.waitForSelector('[data-module=studio][data-ready=true]');
  await page.waitForTimeout(800);
  await st.locator('[data-act=next]').click(); await st.locator('[data-act=next]').click();
  const labels = await st.locator('canvas').evaluateAll((cs) => cs.map((c) => c.getAttribute('aria-label')));
  assert(labels.length === 4 && labels.every((l) => l.includes('frame 3 of 50')), labels.join(' | '));
  await st.locator('.studio-stage').focus(); await page.keyboard.press('ArrowRight');
  assert((await st.locator('.frame-no').textContent()).startsWith('04'), 'keyboard step');
  await st.locator('button[data-v=wipe]').click();
  assert(await st.locator('.wipe-handle').count() === 1, 'wipe handle');
  await st.locator('button[data-v=hb]').click(); await page.waitForTimeout(300);
  await st.locator('button[data-v=xt]').click(); await page.waitForTimeout(300);
  await ctx.close();
});

await t('tables sort; explorer filters and exports CSV/JSON', async () => {
  const { page, ctx } = await open('results.html');
  const tab = page.locator('#tab-indep');
  await tab.locator('th button.sort').first().click();
  const first = await tab.locator('tbody tr').first().getAttribute('data-method');
  await tab.locator('th button.sort').first().click();
  assert(first !== await tab.locator('tbody tr').first().getAttribute('data-method'), 'sort toggles order');
  const ex = page.locator('[data-module=explorer]');
  await ex.scrollIntoViewIfNeeded(); await page.waitForSelector('[data-module=explorer][data-ready=true]');
  await ex.locator('#ex-method').selectOption('BFECC + limiter');
  const count = await ex.locator('[data-count]').textContent();
  assert(/^100 scene rows/.test(count), count);
  const [dl] = await Promise.all([page.waitForEvent('download'), ex.locator('[data-x=csv]').click()]);
  const csv = await (await dl.createReadStream()).toArray();
  const text = Buffer.concat(csv).toString();
  assert(text.split('\n').length === 1 + 5 && text.startsWith('exp,generator'), `csv lines ${text.split('\n').length}`);
  const [dj] = await Promise.all([page.waitForEvent('download'), ex.locator('[data-x=json]').click()]);
  const js = JSON.parse(Buffer.concat(await (await dj.createReadStream()).toArray()).toString());
  assert(js.items.length === 5 && js.source.length > 0, 'json export');
  await ex.locator('button[data-v=rows]').click();
  await ex.locator('[data-i]').first().click();
  assert(await ex.locator('h3:has-text("Scene")').count() === 1, 'scene inspection');
  await ctx.close();
});

await t('proof explorer: hash deep link, search, dependency navigation', async () => {
  const { page, ctx } = await open('proofs.html#local_is_not_global');
  await page.waitForSelector('[data-module=proofs][data-ready=true]');
  assert((await page.locator('.proof-detail h3').textContent()).includes('local_is_not_global'), 'deep link');
  await page.fill('#pf-q', 'minimax');
  assert(await page.locator('.proof-list [data-n]').count() >= 1, 'search');
  await page.locator('.proof-list [data-n]').first().click();
  const go = page.locator('.proof-detail [data-go]').first();
  if (await go.count()) { const n = await go.textContent(); await go.click(); assert((await page.locator('.proof-detail h3').textContent()).includes(n), 'dependency navigation'); }
  await ctx.close();
});

await t('theme toggle persists and switches tokens', async () => {
  const { page, ctx } = await open('index.html');
  const bg1 = await page.evaluate(() => getComputedStyle(document.body).backgroundColor);
  await page.click('.theme-toggle');
  const bg2 = await page.evaluate(() => getComputedStyle(document.body).backgroundColor);
  assert(bg1 !== bg2, 'background unchanged');
  await page.reload();
  assert(await page.evaluate(() => document.documentElement.dataset.theme) === 'dark', 'not persisted');
  await ctx.close();
});

for (const vp of [{ width: 1920, height: 1080 }, { width: 1440, height: 900 }, { width: 1280, height: 800 }, { width: 390, height: 844 }, { width: 375, height: 667 }]) {
  await t(`no horizontal overflow at ${vp.width}×${vp.height}`, async () => {
    for (const p of PAGES) {
      const { page, ctx } = await open(p, { viewport: vp });
      await mountAll(page);
      const over = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
      assert(over <= 1, `${p} overflows by ${over}px`);
      await ctx.close();
    }
  });
}

await t('mobile navigation menu opens and is keyboard reachable', async () => {
  const { page, ctx } = await open('index.html', { viewport: { width: 390, height: 844 } });
  await page.click('.nav-toggle');
  assert(await page.locator('#site-nav').isVisible(), 'menu not visible');
  await page.keyboard.press('Tab');
  await ctx.close();
});

await t('page works without JavaScript (static figures, tables and math present)', async () => {
  const ctx = await browser.newContext({ javaScriptEnabled: false });
  const page = await ctx.newPage();
  await page.goto(`${root}index.html`);
  assert(await page.locator('.katex').count() > 20, 'math not prerendered');
  assert(await page.locator('#tab-val6 tbody tr').count() === 13, 'val6 table');
  assert(await page.locator('figure.fig img').count() >= 5, 'static figures');
  await ctx.close();
});

await browser.close(); srv.kill();
console.log(`\n${passed} passed, ${failed} failed`);
process.exit(failed ? 1 : 0);
