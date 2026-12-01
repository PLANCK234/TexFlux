// Schema checks for public/data/*.json: required keys, finite numbers (or explicit null), no duplicate scene rows,
// known method labels, every metric with a direction, provenance present. usage: node scripts/validate_data.mjs
import { readFileSync, readdirSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const DATA = join(dirname(fileURLToPath(import.meta.url)), '..', 'public', 'data');
const load = (f) => JSON.parse(readFileSync(join(DATA, f), 'utf8'));
const errs = [];
const need = (cond, msg) => { if (!cond) errs.push(msg); };

function walk(x, path, f) {
  if (typeof x === 'number') need(Number.isFinite(x), `${f}: non-finite number at ${path}`);
  else if (Array.isArray(x)) x.forEach((v, i) => walk(v, `${path}[${i}]`, f));
  else if (x && typeof x === 'object') for (const [k, v] of Object.entries(x)) walk(v, `${path}.${k}`, f);
}
for (const f of readdirSync(DATA).filter((x) => x.endsWith('.json'))) {
  const d = load(f);
  walk(d, '$', f);
  if (!['lean.json', 'build_info.json'].includes(f)) need(Array.isArray(d.source) && d.source.every((s) => s.path && /^[0-9a-f]{40}$/.test(s.blob)), `${f}: missing provenance`);
}
const SCHEMA = {
  'convergence.json': ['e7', 'e7b'], 'e1.json': ['rows', 'omega', 'curves'], 'e6.json': ['v', 'band_edges'], 'e8.json': ['a_grid', 'v'],
  'e9.json': ['summary', 'columns', 'cells'], 'stats.json': ['stats', 'verdict6'], 'indep.json': ['analysis'], 'beta.json': ['band_edges', 'summary'], 'explorer.json': ['columns', 'rows', 'metric_direction'],
  'studio.json': ['clips'], 'lean.json': ['counts', 'decls', 'source'],
};
for (const [f, keys] of Object.entries(SCHEMA)) { const d = load(f); for (const k of keys) need(k in d, `${f}: missing key ${k}`); }

const ex = load('explorer.json');
const C = Object.fromEntries(ex.columns.map((c, i) => [c, i]));
const METHODS = new Set(['no propagation', 'bilinear', 'BFECC + limiter', 'cubic BFECC + limiter', 'cubic + energy corr.', 'Lanczos-4', 'Lanczos-4 + limiter', 'MacCormack + limiter', 'OGWM (centred)', 'adaptive BFECC']);
const seen = new Set();
for (const r of ex.rows) {
  need(r.length === ex.columns.length, 'explorer: row length');
  need(METHODS.has(r[C.method]), `explorer: unknown method ${r[C.method]}`);
  need(r[C.a] >= 0 && r[C.a] < 1, `explorer: weight out of range ${r[C.a]}`);
  const key = [r[C.exp], r[C.generator], r[C.level], r[C.clip], r[C.method], r[C.a]].join('|');
  need(!seen.has(key), `explorer: duplicate row ${key}`); seen.add(key);
  for (const m of ex.columns.slice(C.psnr)) need(r[C[m]] === null || Number.isFinite(r[C[m]]), `explorer: bad value ${m}`);
}
for (const m of ex.columns.slice(C.psnr)) need(['higher', 'lower'].includes(ex.metric_direction[m]), `explorer: no direction for ${m}`);
const lean = load('lean.json');
need(lean.counts.theorems === lean.decls.filter((d) => d.kind !== 'def').length, 'lean: count mismatch');
need(!lean.audit || lean.audit.matchesSources, 'lean: axiom audit is stale');

console.log(errs.length ? errs.slice(0, 30).join('\n') : `data valid: ${readdirSync(DATA).length} files, ${ex.rows.length} explorer rows, ${lean.counts.theorems} theorems`);
process.exit(errs.length ? 1 : 0);
