// Experiment explorer: filter / aggregate / sort / export the per-scene rows of public/data/explorer.json.
import { chart, legend, loadJSON, fmt, METHOD } from './plot.js';

const STYLE = { 'no propagation': 'none', bilinear: 'bilinear', 'BFECC + limiter': 'bfecc', 'cubic BFECC + limiter': 'bfecc_cubic',
  'cubic + energy corr.': 'catmull', 'Lanczos-4': 'lanczos', 'Lanczos-4 + limiter': 'lanczos_lim', 'MacCormack + limiter': 'maccormack',
  'OGWM (centred)': 'ogwm', 'adaptive BFECC': 'adaptive' };
const DIMS = ['exp', 'generator', 'level', 'method', 'a'];
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

export async function mount(root) {
  const d = await loadJSON(root.dataset.src);
  const main = root.querySelector('.lab-main');
  main.innerHTML = '';
  const C = Object.fromEntries(d.columns.map((c, i) => [c, i]));
  const METRICS = d.columns.slice(C.psnr);
  const rows = d.rows;
  const uniq = (k) => [...new Set(rows.map((r) => r[C[k]]))].sort((x, y) => (typeof x === 'number' ? x - y : String(x).localeCompare(String(y))));
  const F = { exp: 'all', generator: 'all', level: 'all', method: 'all', a: 'all', q: '' };
  let view = 'agg', sort = { key: 'method', dir: 1 }, page = 0, visible = new Set(['psnr', 'lpips', 'dists', 'warp_dis', 'warp_raft', 'e_temporal']), cx = 'warp_dis', cy = 'lpips', inspect = null;

  // ---------------------------------------------------------------- filter bar
  const bar = document.createElement('div'); bar.className = 'filter-bar';
  const sel = (k, label, vals, fmtv = String) => `<div class="ctl"><label for="ex-${k}">${label}</label><select id="ex-${k}" data-f="${k}"><option value="all">all</option>${vals.map((v) => `<option value="${esc(v)}">${esc(fmtv(v))}</option>`).join('')}</select></div>`;
  bar.innerHTML = sel('exp', 'Experiment', uniq('exp'), (v) => (v === 'val6' ? 'val6 (pre-registered set)' : 'indep (post hoc)'))
    + sel('generator', 'Generator', uniq('generator')) + sel('level', 'Degradation', uniq('level')) + sel('method', 'Transport', uniq('method'))
    + sel('a', 'Weight a', uniq('a'), (v) => v.toFixed(1))
    + `<div class="ctl"><label for="ex-q">Scene id</label><input type="search" id="ex-q" placeholder="e.g. 120"></div>`;
  main.appendChild(bar);
  const acts = document.createElement('div'); acts.className = 'explorer-actions';
  acts.innerHTML = `<div class="seg" role="group" aria-label="View"><button type="button" data-v="agg" aria-pressed="true">Aggregate</button><button type="button" data-v="rows" aria-pressed="false">Per scene</button></div>
    <span data-count></span><span class="spacer"></span>
    <button class="icon-btn" type="button" data-x="reset">Reset filters</button><button class="icon-btn" type="button" data-x="csv">Export CSV</button><button class="icon-btn" type="button" data-x="json">Export JSON</button>`;
  main.appendChild(acts);
  const colBar = document.createElement('div'); colBar.className = 'explorer-actions';
  colBar.innerHTML = `<span>Columns</span><div class="chips">${METRICS.map((m) => `<button class="chip" type="button" data-c="${m}" aria-pressed="${visible.has(m)}">${esc(d.metric_label[m])} ${d.metric_direction[m] === 'lower' ? '↓' : '↑'}</button>`).join('')}</div>`;
  main.appendChild(colBar);
  const body = document.createElement('div'); body.style.padding = '1rem 1.1rem'; main.appendChild(body);
  const chartBox = document.createElement('div'); const tableBox = document.createElement('div'); const insBox = document.createElement('div');
  body.append(chartBox, tableBox, insBox);

  bar.addEventListener('input', (e) => { const t = e.target; if (t.dataset.f) F[t.dataset.f] = t.value; if (t.id === 'ex-q') F.q = t.value.trim(); page = 0; render(); });
  acts.addEventListener('click', (e) => {
    const v = e.target.closest('[data-v]')?.dataset.v, x = e.target.closest('[data-x]')?.dataset.x;
    if (v) { view = v; acts.querySelectorAll('[data-v]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.v === v))); page = 0; render(); }
    if (x === 'reset') { Object.assign(F, { exp: 'all', generator: 'all', level: 'all', method: 'all', a: 'all', q: '' }); bar.querySelectorAll('select').forEach((s) => (s.value = 'all')); bar.querySelector('#ex-q').value = ''; render(); }
    if (x === 'csv' || x === 'json') exportView(x);
  });
  colBar.addEventListener('click', (e) => {
    const b = e.target.closest('[data-c]'); if (!b) return;
    const m = b.dataset.c; visible.has(m) ? visible.delete(m) : visible.add(m); b.setAttribute('aria-pressed', String(visible.has(m))); render();
  });

  const filtered = () => rows.filter((r) => DIMS.every((k) => F[k] === 'all' || String(r[C[k]]) === F[k]) && (!F.q || String(r[C.clip]).includes(F.q)));
  function aggregate(rs) {
    const groups = new Map();
    for (const r of rs) {
      const key = DIMS.map((k) => r[C[k]]).join('|');
      if (!groups.has(key)) groups.set(key, { key: Object.fromEntries(DIMS.map((k) => [k, r[C[k]]])), rs: [] });
      groups.get(key).rs.push(r);
    }
    return [...groups.values()].map((g) => {
      const out = { ...g.key, n: g.rs.length };
      for (const m of METRICS) {
        const v = g.rs.map((r) => r[C[m]]).filter((x) => x !== null && Number.isFinite(x));
        if (!v.length) { out[m] = null; continue; }
        const mean = v.reduce((p, q) => p + q, 0) / v.length;
        const sd = v.length > 1 ? Math.sqrt(v.reduce((p, q) => p + (q - mean) ** 2, 0) / (v.length - 1)) : 0;
        out[m] = { mean, ci: (1.96 * sd) / Math.sqrt(v.length), n: v.length };
      }
      return out;
    });
  }
  function current() {
    const rs = filtered();
    if (view === 'rows') return { kind: 'rows', items: rs.map((r) => Object.fromEntries(d.columns.map((c, i) => [c, r[i]]))) };
    return { kind: 'agg', items: aggregate(rs) };
  }
  const val = (it, k) => { const v = it[k]; return v && typeof v === 'object' ? v.mean : v; };
  function render() {
    const cur = current();
    const items = [...cur.items].sort((x, y) => {
      const a = val(x, sort.key), b = val(y, sort.key);
      if (a === null || a === undefined) return 1; if (b === null || b === undefined) return -1;
      return (typeof a === 'number' ? a - b : String(a).localeCompare(String(b))) * sort.dir;
    });
    acts.querySelector('[data-count]').textContent = `${filtered().length.toLocaleString('en')} scene rows${cur.kind === 'agg' ? ` in ${items.length} groups` : ''}`;
    drawChart(cur.kind === 'agg' ? cur.items : aggregate(filtered()));
    const ms = METRICS.filter((m) => visible.has(m));
    const dimCols = cur.kind === 'agg' ? [...DIMS, 'n'] : ['exp', 'generator', 'level', 'clip', 'method', 'a'];
    const head = [...dimCols, ...ms].map((k) => {
      const lab = METRICS.includes(k) ? `${esc(d.metric_label[k])} <span class="dir">${d.metric_direction[k] === 'lower' ? '↓' : '↑'}</span>` : k === 'a' ? 'a' : k;
      return `<th scope="col" class="${METRICS.includes(k) ? '' : 'l'}" ${sort.key === k ? `aria-sort="${sort.dir > 0 ? 'ascending' : 'descending'}"` : ''}><button class="sort" type="button" data-s="${k}">${lab}</button></th>`;
    }).join('');
    const PAGE = 100, shown = cur.kind === 'rows' ? items.slice(page * PAGE, (page + 1) * PAGE) : items;
    const cell = (it, k) => {
      const v = it[k];
      if (METRICS.includes(k)) {
        if (v === null || v === undefined) return '<td class="muted">—</td>';
        if (typeof v === 'object') return `<td>${fmt(v.mean, k === 'psnr' ? 3 : 4)}${v.n > 1 ? ` <span class="muted">±${fmt(v.ci, k === 'psnr' ? 3 : 4)}</span>` : ''}</td>`;
        return `<td>${fmt(v, k === 'psnr' ? 3 : 4)}</td>`;
      }
      if (k === 'method') return `<td class="l"><span style="display:inline-flex;gap:.4rem;align-items:center"><svg width="16" height="8" aria-hidden="true"><line x1="1" y1="4" x2="15" y2="4" style="stroke:${METHOD[STYLE[v]]?.color};stroke-width:2.4;stroke-dasharray:${METHOD[STYLE[v]]?.dash}"/></svg>${esc(v)}</span></td>`;
      if (k === 'clip') return `<td class="l"><button class="chip" type="button" data-i="${esc(it.exp)}|${esc(it.generator)}|${esc(it.level)}|${esc(v)}">${esc(v)}</button></td>`;
      if (k === 'a') return `<td class="l">${v.toFixed(1)}</td>`;
      return `<td class="l">${esc(v)}</td>`;
    };
    tableBox.innerHTML = `<div class="table-wrap" style="max-height:34rem"><table class="data"><thead><tr>${head}</tr></thead><tbody>${shown.map((it) => `<tr>${[...dimCols, ...ms].map((k) => cell(it, k)).join('')}</tr>`).join('')}</tbody>
      <caption>${cur.kind === 'agg' ? 'Mean across scenes ± half-width of a normal 95% interval; n = number of scenes.' : 'Click a scene id to compare all transports and weights for that scene.'}
      ${cur.kind === 'rows' && items.length > PAGE ? ` Rows ${page * PAGE + 1}–${Math.min(items.length, (page + 1) * PAGE)} of ${items.length}. <button class="chip" type="button" data-p="-1" ${page ? '' : 'disabled'}>previous</button> <button class="chip" type="button" data-p="1" ${(page + 1) * PAGE < items.length ? '' : 'disabled'}>next</button>` : ''}</caption></table></div>`;
    tableBox.querySelectorAll('[data-s]').forEach((b) => b.addEventListener('click', () => { const k = b.dataset.s; sort = { key: k, dir: sort.key === k ? -sort.dir : 1 }; render(); }));
    tableBox.querySelectorAll('[data-p]').forEach((b) => b.addEventListener('click', () => { page += +b.dataset.p; render(); }));
    tableBox.querySelectorAll('[data-i]').forEach((b) => b.addEventListener('click', () => { inspect = b.dataset.i; drawInspect(); insBox.scrollIntoView({ block: 'nearest' }); }));
    drawInspect();
  }
  function drawChart(groups) {
    chartBox.innerHTML = '';
    const head = document.createElement('div'); head.className = 'btn-row'; head.style.alignItems = 'end';
    const opt = (s) => METRICS.map((m) => `<option value="${m}" ${m === s ? 'selected' : ''}>${esc(d.metric_label[m])} (${d.metric_direction[m]} is better)</option>`).join('');
    head.innerHTML = `<div class="ctl" style="min-width:14rem"><label for="ex-cx">Horizontal</label><select id="ex-cx">${opt(cx)}</select></div><div class="ctl" style="min-width:14rem"><label for="ex-cy">Vertical</label><select id="ex-cy">${opt(cy)}</select></div>`;
    chartBox.appendChild(head);
    head.querySelector('#ex-cx').addEventListener('change', (e) => { cx = e.target.value; render(); });
    head.querySelector('#ex-cy').addEventListener('change', (e) => { cy = e.target.value; render(); });
    // series = (exp, generator, level, method); points over a
    const series = new Map();
    for (const g of groups) {
      if (!g[cx] || !g[cy]) continue;
      const k = `${g.exp}|${g.generator}|${g.level}|${g.method}`;
      if (!series.has(k)) series.set(k, { g, pts: [] });
      series.get(k).pts.push([g[cx].mean, g[cy].mean, g.a]);
    }
    const all = [...series.values()].flatMap((s) => s.pts);
    if (!all.length) { chartBox.insertAdjacentHTML('beforeend', '<p class="small muted">No values for this pair of metrics under the current filters.</p>'); return; }
    const pad = (lo, hi) => { const r = hi - lo || Math.abs(hi) * 0.1 || 1; return [lo - r * 0.08, hi + r * 0.08]; };
    const xs = all.map((p) => p[0]), ys = all.map((p) => p[1]);
    const box = document.createElement('div'); chartBox.appendChild(box);
    const nSeries = series.size;
    box.innerHTML = `<p class="chart-title">${esc(d.metric_label[cy])} against ${esc(d.metric_label[cx])}</p><p class="chart-sub">group means; each line joins the weights a of one transport (${nSeries} line${nSeries === 1 ? '' : 's'})${nSeries > 8 ? ' · narrow the filters (e.g. one generator and level) for a readable plot' : ''}</p>`;
    const c = chart(box, { width: 980, height: 380, x: { domain: pad(Math.min(...xs), Math.max(...xs)), label: `${d.metric_label[cx]} (${d.metric_direction[cx]} is better)` }, y: { domain: pad(Math.min(...ys), Math.max(...ys)), label: `${d.metric_label[cy]} (${d.metric_direction[cy]} is better)` }, margin: { left: 64 } });
    const legendItems = new Map();
    for (const { g, pts } of series.values()) {
      pts.sort((p, q) => p[2] - q[2]);
      const st = STYLE[g.method];
      if (pts.length > 1) c.line(pts, { key: st, width: 1.6 });
      c.dots(pts.map((p) => [p[0], p[1], { title: `${g.method} · ${g.generator} · ${g.level} · a = ${p[2].toFixed(1)}\n${d.metric_label[cx]} ${p[0].toFixed(4)} · ${d.metric_label[cy]} ${p[1].toFixed(4)}` }]), { key: st, r: g.method === 'no propagation' ? 5 : 3.5, shape: g.method === 'no propagation' ? 'diamond' : 'circle' });
      legendItems.set(g.method, st);
    }
    legend(box, [...legendItems].map(([m, st]) => ({ key: st, label: m })));
  }
  function drawInspect() {
    if (!inspect) { insBox.innerHTML = ''; return; }
    const [exp, gen, lvl, clip] = inspect.split('|');
    const rs = rows.filter((r) => r[C.exp] === exp && r[C.generator] === gen && r[C.level] === lvl && String(r[C.clip]) === clip).sort((x, y) => x[C.method].localeCompare(y[C.method]) || x[C.a] - y[C.a]);
    const ms = METRICS.filter((m) => rs.some((r) => r[C[m]] !== null));
    insBox.innerHTML = `<h3>Scene ${esc(clip)} · ${esc(exp)} · ${esc(gen)} · ${esc(lvl)} <button class="chip" type="button" data-close>close</button></h3>
      <div class="table-wrap"><table class="data"><thead><tr><th class="l" scope="col">transport</th><th class="l" scope="col">a</th>${ms.map((m) => `<th scope="col">${esc(d.metric_label[m])} <span class="dir">${d.metric_direction[m] === 'lower' ? '↓' : '↑'}</span></th>`).join('')}</tr></thead>
      <tbody>${rs.map((r) => `<tr><td class="l">${esc(r[C.method])}</td><td class="l">${r[C.a].toFixed(1)}</td>${ms.map((m) => `<td>${r[C[m]] === null ? '—' : fmt(r[C[m]], m === 'psnr' ? 3 : 4)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
    insBox.querySelector('[data-close]').addEventListener('click', () => { inspect = null; drawInspect(); });
  }
  function exportView(kind) {
    const cur = current();
    let blob, name = `texflux_${cur.kind}_${Date.now()}`;
    if (kind === 'json') {
      blob = new Blob([JSON.stringify({ filters: F, view: cur.kind, source: d.source, items: cur.items }, null, 1)], { type: 'application/json' });
      name += '.json';
    } else {
      const cols = cur.kind === 'agg' ? [...DIMS, 'n', ...METRICS.flatMap((m) => [`${m}_mean`, `${m}_ci95`])] : d.columns;
      const lines = [cols.join(',')];
      for (const it of cur.items) {
        lines.push(cols.map((c) => {
          let v;
          if (cur.kind === 'agg' && c.endsWith('_mean')) v = it[c.slice(0, -5)]?.mean;
          else if (cur.kind === 'agg' && c.endsWith('_ci95')) v = it[c.slice(0, -5)]?.ci;
          else v = it[c];
          if (v === null || v === undefined) return '';
          const s = String(v); return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
        }).join(','));
      }
      blob = new Blob([lines.join('\n')], { type: 'text/csv' });
      name += '.csv';
    }
    const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = name; a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  }
  // sensible default: one generator/level so the chart is readable
  F.exp = 'indep'; F.generator = 'our pipeline (RDG)';
  bar.querySelector('#ex-exp').value = 'indep'; bar.querySelector('#ex-generator').value = 'our pipeline (RDG)';
  cx = 'warp_raft'; cy = 'lpips';
  render();
}
