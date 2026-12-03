// Static build for the TexFlux website: page templates -> dist/, with KaTeX rendered at build time (no client-side math
// engine needed), shared layout, research assets copied from the repository (paper PDF, figures) and a provenance
// manifest. All URLs are relative, so the site works under any GitHub Pages base path.
//
// usage: node scripts/build.mjs        (output: website/dist)
import { readFileSync, writeFileSync, mkdirSync, cpSync, rmSync, readdirSync, existsSync, statSync } from 'node:fs';
import { join, dirname, relative } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createHash } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import katex from 'katex';
import { TABLES } from './tables.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const WEB = join(HERE, '..');
const REPO = join(WEB, '..');
const SRC = join(WEB, 'src');
const DIST = join(WEB, 'dist');
const site = JSON.parse(readFileSync(join(WEB, 'site.config.json'), 'utf8'));

// ------------------------------------------------------------------ KaTeX
const MACROS = {
  '\\Hr': '\\hat H', '\\E': '\\mathbb{E}', '\\Re': '\\operatorname{Re}', '\\Im': '\\operatorname{Im}',
  '\\Et': 'E_{\\mathrm{temp}}',
};
function renderMath(tex, displayMode) {
  try {
    return katex.renderToString(tex, { displayMode, throwOnError: true, strict: 'warn', macros: { ...MACROS }, output: 'htmlAndMathml' });
  } catch (e) {
    throw new Error(`KaTeX error in "${tex.slice(0, 80)}": ${e.message}`);
  }
}
/** Render \[...\] and \(...\) outside <script>, <style>, <pre>, <code>, <textarea>. */
function mathify(html) {
  const parts = html.split(/(<(script|style|pre|code|textarea)\b[\s\S]*?<\/\2>)/g);
  let out = '';
  for (let i = 0; i < parts.length; i++) {
    const p = parts[i];
    if (p === undefined) continue;
    if (/^(script|style|pre|code|textarea)$/.test(p)) continue; // captured group name
    if (/^<(script|style|pre|code|textarea)\b/.test(p)) { out += p; continue; }
    out += p
      .replace(/\\\[([\s\S]+?)\\\]/g, (_, t) => renderMath(decode(t), true))
      .replace(/\\\(([\s\S]+?)\\\)/g, (_, t) => renderMath(decode(t), false));
  }
  return out;
}
const decode = (t) => t.replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&');

// ------------------------------------------------------------------ layout
const NAV = [
  ['index.html', 'Paper'], ['lab.html', 'Interactive Lab'], ['results.html', 'Experiments'], ['proofs.html', 'Lean Proofs'],
];
function layout({ title, description, page, body, toc }) {
  const nav = NAV.map(([href, label]) =>
    `<a href="${href}"${href.startsWith(page) ? ' aria-current="page"' : ''}>${label}</a>`).join('');
  const tocHtml = toc ? `<nav class="toc" aria-label="On this page"><button class="toc-toggle" type="button" aria-expanded="false" aria-controls="toc-panel">☰ Contents</button><div class="toc-panel" id="toc-panel"><p class="toc-title">On this page</p><ol>${toc
    .map(([id, label]) => `<li><a href="#${id}">${label}</a></li>`).join('')}</ol></div></nav>` : '';
  return `<!doctype html>
<html lang="en" data-theme="auto">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${title}</title>
<meta name="description" content="${description}">
<meta property="og:title" content="${title}">
<meta property="og:description" content="${description}">
<meta property="og:type" content="website">
<meta name="color-scheme" content="light dark">
<link rel="icon" href="assets/favicon.svg" type="image/svg+xml">
<link rel="stylesheet" href="vendor/katex/katex.min.css">
<link rel="stylesheet" href="css/fonts.css">
<link rel="stylesheet" href="css/site.css">
<script>try{const t=localStorage.getItem('texflux-theme');if(t)document.documentElement.dataset.theme=t}catch(e){}</script>
</head>
<body data-page="${page}">
<a class="skip" href="#main">Skip to content</a>
<header class="site-header">
  <div class="site-header-inner">
    <a class="brand" href="index.html" aria-label="Stably Wrong home"><span class="brand-mark" aria-hidden="true"></span>Stably Wrong</a>
    <button class="nav-toggle" aria-expanded="false" aria-controls="site-nav">Menu</button>
    <nav id="site-nav" class="site-nav" aria-label="Site">${nav}</nav>
    <button class="theme-toggle" type="button" aria-label="Switch colour theme" title="Switch colour theme">
      <svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"><circle cx="12" cy="12" r="5" fill="none" stroke="currentColor" stroke-width="1.6"/><path d="M12 7a5 5 0 0 1 0 10z" fill="currentColor"/></svg>
    </button>
  </div>
</header>
<div class="page-grid${toc ? ' has-toc' : ''}">
${tocHtml}
<main id="main">
${body}
</main>
</div>
<footer class="site-footer">
  <div class="footer-inner">
    <p><strong>Stably Wrong</strong> · ${site.statusLine}</p>
    <p>Built from repository commit <code data-build-commit>${BUILD.commit.slice(0, 7)}</code>${BUILD.dirty ? ' with uncommitted changes to the paper' : ''} on ${BUILD.date}.
    Every number on this site is read from the experiment files listed in the <a href="data/provenance.json">provenance manifest</a>.</p>
    <p>Video frames: REDS dataset (Nah et al., CVPR-W 2019), used for research illustration. No tracking, no external requests.</p>
  </div>
</footer>
<script type="module" src="js/common.js"></script>
</body>
</html>`;
}

// ------------------------------------------------------------------ build info
const BUILD = {
  commit: execFileSync('git', ['rev-parse', 'HEAD'], { cwd: REPO }).toString().trim(),
  dirty: execFileSync('git', ['status', '--porcelain', 'texflux/paper'], { cwd: REPO }).toString().trim().length > 0,
  date: new Date().toISOString().slice(0, 10),
};

// ------------------------------------------------------------------ pages
function parsePage(file) {
  const raw = readFileSync(join(SRC, 'pages', file), 'utf8');
  const m = raw.match(/^<!--\s*(\{[\s\S]*?\})\s*-->\s*/);
  if (!m) throw new Error(`${file}: missing front matter`);
  const meta = JSON.parse(m[1]);
  let body = raw.slice(m[0].length);
  body = body.replace(/\{\{table:(\w+)\}\}/g, (_, k) => {
    if (!TABLES[k]) throw new Error(`${file}: unknown table ${k}`);
    return TABLES[k]();
  });
  body = body.replace(/\{\{(\w+)\}\}/g, (_, k) => {
    if (k in site) return site[k];
    if (k === 'commit') return BUILD.commit;
    if (k === 'commitShort') return BUILD.commit.slice(0, 7);
    if (k === 'leanToolchain') return readFileSync(join(REPO, 'formal', 'lean-toolchain'), 'utf8').trim().replace('leanprover/lean4:', '');
    throw new Error(`${file}: unknown placeholder ${k}`);
  });
  return { meta, body };
}

rmSync(DIST, { recursive: true, force: true });
mkdirSync(DIST, { recursive: true });
const pages = readdirSync(join(SRC, 'pages')).filter((f) => f.endsWith('.html'));
for (const f of pages) {
  const { meta, body } = parsePage(f);
  const html = mathify(layout({ ...meta, page: f.replace('.html', ''), body }));
  writeFileSync(join(DIST, f), html);
}

// ------------------------------------------------------------------ static assets
cpSync(join(SRC, 'css'), join(DIST, 'css'), { recursive: true });
cpSync(join(SRC, 'js'), join(DIST, 'js'), { recursive: true });
cpSync(join(SRC, 'assets'), join(DIST, 'assets'), { recursive: true });
cpSync(join(WEB, 'public'), DIST, { recursive: true });
// KaTeX css + fonts
mkdirSync(join(DIST, 'vendor', 'katex'), { recursive: true });
cpSync(join(WEB, 'node_modules', 'katex', 'dist', 'katex.min.css'), join(DIST, 'vendor', 'katex', 'katex.min.css'));
cpSync(join(WEB, 'node_modules', 'katex', 'dist', 'fonts'), join(DIST, 'vendor', 'katex', 'fonts'), { recursive: true });
// text fonts (OFL), latin subsets only
const fontDir = join(DIST, 'vendor', 'fonts'); mkdirSync(fontDir, { recursive: true });
for (const [pkg, file] of [
  ['@fontsource-variable/source-serif-4', 'source-serif-4-latin-opsz-normal.woff2'],
  ['@fontsource-variable/source-serif-4', 'source-serif-4-latin-opsz-italic.woff2'],
  ['@fontsource-variable/inter', 'inter-latin-opsz-normal.woff2'],
  ['@fontsource/jetbrains-mono', 'jetbrains-mono-latin-400-normal.woff2'],
]) cpSync(join(WEB, 'node_modules', pkg, 'files', file), join(fontDir, file));

// research assets from the repository (copied, never modified)
const ASSETS = [
  ['texflux/paper/main.pdf', 'paper/texflux.pdf'],
  ...['fig_teaser', 'fig_pipeline', 'fig_transport', 'fig_budget', 'fig_theory_checks', 'fig_phase', 'fig_frontier', 'fig_qualitative_main', 'fig_qualitative_more'].flatMap((f) => [[`texflux/figures/${f}.png`, `figures/${f}.png`], [`texflux/figures/${f}.pdf`, `figures/${f}.pdf`]]),
];
const provenance = { generated: BUILD.date, commit: BUILD.commit, paperDirty: BUILD.dirty, assets: [], data: [] };
for (const [src, dst] of ASSETS) {
  const from = join(REPO, src);
  if (!existsSync(from)) { console.warn('missing asset', src); continue; }
  mkdirSync(dirname(join(DIST, dst)), { recursive: true });
  cpSync(from, join(DIST, dst));
  provenance.assets.push({ path: dst, source: src, sha256: createHash('sha256').update(readFileSync(from)).digest('hex'), bytes: statSync(from).size });
}
for (const f of readdirSync(join(WEB, 'public', 'data')).filter((x) => x.endsWith('.json'))) {
  const d = JSON.parse(readFileSync(join(WEB, 'public', 'data', f), 'utf8'));
  provenance.data.push({ path: `data/${f}`, sources: d.source ?? null, experiment: d.experiment ?? null });
}
provenance.media = {
  note: 'Presentation frames produced by website/scripts/make_media.py from cached outputs (no inference): '
    + 'main-validation (val6) clips 120/192/096 (hard, our pipeline) re-propagated with texflux/eptp at a = 0.8; '
    + 'Motivating-pipeline panels cropped from texflux/videos/compare_*.mp4.',
  script: 'website/scripts/make_media.py',
};
writeFileSync(join(DIST, 'data', 'provenance.json'), JSON.stringify(provenance, null, 1));
writeFileSync(join(DIST, '.nojekyll'), '');
const size = (p) => statSync(p).isDirectory() ? readdirSync(p).reduce((s, f) => s + size(join(p, f)), 0) : statSync(p).size;
console.log(`built ${pages.length} pages -> ${relative(WEB, DIST)} (${(size(DIST) / 1048576).toFixed(1)} MiB)`);
