// Propagation-benefit phase diagram (Proposition 4). Exact closed form of formal/TexFlux/Benefit.lean (benefitF), G = 1.
// Heatmap: relative change of the error to the truth at the chosen weight a, over two selectable parameters; dotted
// contour: Λ = 0 (local criterion). Linked 1-D curve E(a)/E(0) with tangent at 0 (slope −2Λ) and the optimum.
import * as N from './numerics.js';
import { chart, legend, slider, loadJSON, fmt, cssColor, hexToRgb, el } from './plot.js';

const PARAMS = {
  gamma: { label: 'γ (share of g reproduced)', min: -0.5, max: 2.5, step: 0.01, sym: 'γ' },
  P: { label: '|b⊥| (orthogonal bias)', min: 0, max: 1.5, step: 0.01, sym: '|b⊥|' },
  s2: { label: 'σ² (random texture)', min: 0, max: 1.5, step: 0.01, sym: 'σ²' },
  rho: { label: 'ρ (lag-one correlation)', min: -0.9, max: 0.99, step: 0.01, sym: 'ρ' },
  h: { label: 'h (transport amplitude)', min: 0, max: 1, step: 0.01, sym: 'h' },
  a: { label: 'a (propagation weight)', min: 0, max: 0.99, step: 0.01, sym: 'a' },
};
const PRESETS = {
  counter: { label: 'Counterexample (a = 2/3)', v: { gamma: 2, P: 0, s2: 0, rho: 0, h: 0.5, a: 0.667 } },
  harm: { label: 'Small weights hurt', v: { gamma: 0.5, P: 0, s2: 0.02, rho: 0.9, h: 0.5, a: 0.3 } },
  hall: { label: 'Hallucination-dominated', v: { gamma: 0.1, P: 0.5, s2: 0.3, rho: 0.6, h: 0.6, a: 0.8 } },
  exact: { label: 'Exact transport', v: { gamma: 1.3, P: 0.3, s2: 0.3, rho: 0.5, h: 1, a: 0.8 } },
};
const RES = 120;

export async function mount(root) {
  const controls = root.querySelector('.controls'), main = root.querySelector('.lab-main');
  main.innerHTML = '';
  const e8 = await loadJSON(root.dataset.e8).catch(() => null);
  const V = { gamma: 0.1, P: 0.5, s2: 0.3, rho: 0.6, h: 0.6, a: 0.8 };
  let ax = 'gamma', ay = 'h', bandInfo = null;
  const sliders = {};
  const gt = (t) => { const d = document.createElement('p'); d.className = 'group-title'; d.textContent = t; controls.appendChild(d); };
  gt('Map axes');
  const axes = document.createElement('div'); axes.className = 'ctl';
  const opts = (sel) => Object.entries(PARAMS).map(([k, p]) => `<option value="${k}" ${k === sel ? 'selected' : ''}>${p.label}</option>`).join('');
  axes.innerHTML = `<label for="ph-x">Horizontal</label><select id="ph-x">${opts(ax)}</select><label for="ph-y">Vertical</label><select id="ph-y">${opts(ay)}</select>`;
  controls.appendChild(axes);
  axes.addEventListener('change', (e) => {
    const sx = axes.querySelector('#ph-x').value, sy = axes.querySelector('#ph-y').value;
    if (sx === sy) { e.target.value = e.target.id === 'ph-x' ? ax : ay; return; }
    ax = sx; ay = sy; draw();
  });
  gt('Parameters (G = |g| = 1)');
  for (const [k, p] of Object.entries(PARAMS)) {
    sliders[k] = slider(controls, { id: `ph-${k}`, label: p.label, min: p.min, max: p.max, step: p.step, value: V[k], format: (v) => v.toFixed(2), onInput: (v) => { V[k] = v; bandInfo = null; draw(); } });
  }
  gt('Presets');
  const pr = document.createElement('div'); pr.className = 'btn-row';
  pr.innerHTML = Object.entries(PRESETS).map(([k, p]) => `<button class="icon-btn" type="button" data-p="${k}">${p.label}</button>`).join('');
  controls.appendChild(pr);
  const setAll = (v) => { for (const k of Object.keys(V)) { V[k] = v[k]; sliders[k].set(v[k]); } };
  pr.addEventListener('click', (e) => { const k = e.target.closest('[data-p]')?.dataset.p; if (!k) return; setAll(PRESETS[k].v); bandInfo = null; if (k === 'counter') { ax = 'a'; ay = 'h'; syncAxes(); } draw(); });
  const syncAxes = () => { axes.querySelector('#ph-x').value = ax; axes.querySelector('#ph-y').value = ay; };
  if (e8) {
    gt('Measured bands (benefit test)');
    const bs = document.createElement('div'); bs.className = 'ctl';
    bs.innerHTML = `<label for="ph-band">Load band summary</label><select id="ph-band"><option value="">—</option>${['v1', 'v2'].flatMap((v) => Object.keys(e8.v[v].band).map((b) => `<option value="${v}:${b}">${v}, band ${b} (${e8.band_edges[+b].toFixed(2)}–${e8.band_edges[+b + 1].toFixed(2)} cyc/px)</option>`)).join('')}</select>
      <span class="hint">energy-weighted band averages from texflux/results/longseq/E8_benefit.json</span>`;
    controls.appendChild(bs);
    bs.querySelector('select').addEventListener('change', (e) => {
      if (!e.target.value) return;
      const [v, b] = e.target.value.split(':'), d = e8.v[v].band[b];
      setAll({ gamma: 1 + d.beta_eff, P: Math.sqrt(Math.max(0, d.b_sq_over_g - d.beta_eff ** 2)), s2: d.noise_to_signal, rho: d.rho1, h: Math.min(1, d.h_mean), a: d.a_star_meas });
      bandInfo = { v, b, ...d }; draw();
    });
  }

  const read = document.createElement('div'); main.appendChild(read);
  const grid = document.createElement('div'); grid.className = 'chart-grid'; grid.style.gridTemplateColumns = 'repeat(auto-fit, minmax(20rem, 1fr))'; main.appendChild(grid);
  const leg = document.createElement('div'); main.appendChild(leg);

  const E = (v, a = v.a) => N.groundTruthError(v.h, v.gamma - 1, 1, v.P, v.s2, v.rho, a);  // numerics use beta = gamma - 1
  const L = (v) => N.Lambda(v.h, v.gamma - 1, 1, v.P, v.s2, v.rho);

  function heat() {
    const px = PARAMS[ax], py = PARAMS[ay];
    const b = document.createElement('div'); grid.appendChild(b);
    b.innerHTML = `<p class="chart-title">Change of the error to the truth at ${ax === 'a' || ay === 'a' ? 'each weight' : `a = ${V.a.toFixed(2)}`}</p>
      <p class="chart-sub">blue: propagation helps · red: hurts · grey: within ±1% · dotted: Λ = 0 · ring: current parameters</p>`;
    const c = chart(b, { width: 440, height: 380, x: { domain: [px.min, px.max], label: px.label }, y: { domain: [py.min, py.max], label: py.label }, margin: { left: 56, bottom: 44, top: 10, right: 12 } });
    const cv = document.createElement('canvas'); cv.width = cv.height = RES;
    const ctx = cv.getContext('2d'), im = ctx.createImageData(RES, RES);
    const pos = hexToRgb(cssColor('--div-pos')), neg = hexToRgb(cssColor('--div-neg')), mid = hexToRgb(cssColor('--div-mid'));
    const lam = new Float64Array(RES * RES);
    for (let j = 0; j < RES; j++) for (let i = 0; i < RES; i++) {
      const v = { ...V, [ax]: px.min + ((i + 0.5) / RES) * (px.max - px.min), [ay]: py.max - ((j + 0.5) / RES) * (py.max - py.min) };
      const e0 = E(v, 0), r = e0 > 1e-12 ? (E(v) - e0) / e0 : 0;
      lam[j * RES + i] = L(v);
      const t = Math.max(-1, Math.min(1, r / 0.6)), col = Math.abs(r) < 0.01 ? mid : t < 0 ? pos : neg, u = Math.abs(r) < 0.01 ? 0 : 0.18 + 0.82 * Math.sqrt(Math.abs(t));
      const k = 4 * (j * RES + i);
      for (let q = 0; q < 3; q++) im.data[k + q] = mid[q] + (col[q] - mid[q]) * u;
      im.data[k + 3] = 255;
    }
    ctx.putImageData(im, 0, 0);
    const x0 = c.x(px.min), x1 = c.x(px.max), y0 = c.y(py.max), y1 = c.y(py.min);
    const image = el('image', { x: x0, y: y0, width: x1 - x0, height: y1 - y0, preserveAspectRatio: 'none', href: cv.toDataURL() }, c.data);
    c.data.insertBefore(image, c.data.firstChild);
    image.style.imageRendering = 'pixelated';
    // Λ = 0 contour (cell edges with a sign change)
    const g = el('g', {}, c.data);
    for (let j = 0; j < RES; j++) for (let i = 0; i < RES; i++) {
      const s = Math.sign(lam[j * RES + i]);
      if ((i + 1 < RES && Math.sign(lam[j * RES + i + 1]) !== s) || (j + 1 < RES && Math.sign(lam[(j + 1) * RES + i]) !== s)) {
        el('circle', { cx: x0 + ((i + 1) / RES) * (x1 - x0), cy: y0 + ((j + 1) / RES) * (y1 - y0), r: 0.9, style: 'fill:var(--ink)' }, g);
      }
    }
    c.dots([[V[ax], V[ay]]], { color: 'var(--ink)', r: 6 });
    // click to set parameters
    const hit = el('rect', { x: x0, y: y0, width: x1 - x0, height: y1 - y0, fill: 'transparent', style: 'cursor:crosshair' }, c.over);
    hit.addEventListener('click', (e) => {
      const r = c.svg.getBoundingClientRect(), sx = ((e.clientX - r.left) / r.width) * c.W, sy = ((e.clientY - r.top) / r.height) * c.H;
      V[ax] = +c.x.invert(sx).toFixed(2); V[ay] = +c.y.invert(sy).toFixed(2); sliders[ax].set(V[ax]); sliders[ay].set(V[ay]); bandInfo = null; draw();
    });
    hit.addEventListener('pointermove', (e) => {
      const r = c.svg.getBoundingClientRect(), sx = ((e.clientX - r.left) / r.width) * c.W, sy = ((e.clientY - r.top) / r.height) * c.H;
      const v = { ...V, [ax]: c.x.invert(sx), [ay]: c.y.invert(sy) }, e0 = E(v, 0);
      c.tooltip.innerHTML = `<div class="tt-title">${px.sym} = ${v[ax].toFixed(2)}, ${py.sym} = ${v[ay].toFixed(2)}</div>
        <div class="tt-row"><span>ΔE / E(0)</span><b>${e0 > 1e-12 ? `${(100 * (E(v) - e0) / e0).toFixed(1)}%` : '—'}</b></div><div class="tt-row"><span>Λ</span><b>${L(v).toFixed(3)}</b></div>`;
      c.tooltip.classList.add('on');
      const pxl = ((e.clientX - r.left)), tw = c.tooltip.offsetWidth;
      c.tooltip.style.left = `${pxl + 14 + tw > r.width ? pxl - tw - 14 : pxl + 14}px`; c.tooltip.style.top = `${e.clientY - r.top - 20}px`;
    });
    hit.addEventListener('pointerleave', () => c.tooltip.classList.remove('on'));
    hit.setAttribute('aria-label', 'Benefit map; click to set the two mapped parameters');
  }
  function curve() {
    const b = document.createElement('div'); grid.appendChild(b);
    const e0 = E(V, 0), as = Array.from({ length: 199 }, (_, i) => (0.99 * i) / 198);
    const rel = (a) => (e0 > 1e-12 ? E(V, a) / e0 : NaN);
    const opt = N.optimalWeight(V.h, V.gamma - 1, 1, V.P, V.s2, V.rho);
    const ys = as.map(rel).filter(Number.isFinite), ymax = Math.min(4, Math.max(1.3, ...ys) * 1.05);
    b.innerHTML = '<p class="chart-title">Error to the truth vs propagation weight</p><p class="chart-sub">E(a)/E(0) from the closed form; dashed: tangent at a = 0 (slope −2Λ/E(0))</p>';
    const c = chart(b, { width: 440, height: 380, x: { domain: [0, 1], label: 'propagation weight a' }, y: { domain: [0, ymax], label: 'E(a) / E(0)' }, margin: { left: 56, top: 10, right: 14 } });
    c.hline(1);
    if (e0 > 1e-12) c.line([[0, 1], [Math.min(1, 0.5 / Math.max(1e-6, Math.abs(2 * L(V) / e0))), 1 - 2 * L(V) / e0 * Math.min(1, 0.5 / Math.max(1e-6, Math.abs(2 * L(V) / e0)))]], { color: 'var(--muted)', dash: '5 4', width: 1.5 });
    c.line(as.map((a) => [a, rel(a)]), { key: 'bilinear' });
    c.dots([[0, 1, { title: 'no propagation' }]], { color: 'var(--m-neutral)', r: 5 });
    c.dots([[opt.a, rel(opt.a), { title: `optimum a* = ${opt.a.toFixed(3)}` }]], { color: 'var(--verified)', r: 6, shape: 'diamond' });
    c.dots([[V.a, rel(V.a), { title: `current a = ${V.a.toFixed(2)}` }]], { color: 'var(--ink)', r: 5 });
    if (bandInfo) c.vline(bandInfo.a_star_plugin, 'ref');
    c.label(opt.a, rel(opt.a), `a* = ${opt.a.toFixed(2)}`, { dy: 18, anchor: 'middle' });
    c.hover([{ key: 'bilinear', label: 'E(a)/E(0)', at: rel }], { title: (a) => `a = ${a.toFixed(3)}`, format: (v) => v.toFixed(4) });
  }
  function draw() {
    grid.innerHTML = '';
    const lam = L(V), e0 = E(V, 0), ea = E(V), opt = N.optimalWeight(V.h, V.gamma - 1, 1, V.P, V.s2, V.rho, bandInfo ? 0.95 : 0.99, bandInfo ? 96 : 991);
    const verdict = Math.abs(lam) < 1e-9 ? 'undecided (Λ = 0)' : lam > 0 ? 'yes: small weights lower the error' : 'no: small weights raise the error';
    const glob = ea < e0 - 1e-12 ? 'lower' : ea > e0 + 1e-12 ? 'higher' : 'equal';
    read.innerHTML = `<div class="readouts">
      <div class="readout-cell"><div class="k">Λ (Eq. 13)</div><div class="v">${fmt(lam, 4)}</div></div>
      <div class="readout-cell"><div class="k">local improvement predicted</div><div class="v" style="font-size:.95rem">${verdict}</div></div>
      <div class="readout-cell"><div class="k">E(0), no propagation</div><div class="v">${fmt(e0, 4)}</div></div>
      <div class="readout-cell"><div class="k">E(a) at a = ${V.a.toFixed(2)}</div><div class="v">${fmt(ea, 4)}<small>${glob} than E(0)</small></div></div>
      <div class="readout-cell"><div class="k">${bandInfo ? "model optimum a* (a ≤ 0.95)" : "optimal weight a* (1-D search)"}</div><div class="v">${opt.a.toFixed(3)}<small>E = ${fmt(opt.error, 4)}</small></div></div>
      ${bandInfo ? `<div class="readout-cell"><div class="k">Benefit test ${bandInfo.v} band ${bandInfo.b}: measured a*</div><div class="v">${bandInfo.a_star_meas.toFixed(2)}<small>observation-only rule ${bandInfo.a_star_plugin.toFixed(2)}</small></div></div>` : ''}
      </div>`;
    heat(); curve();
    leg.innerHTML = bandInfo
      ? `<p class="small muted">Band summaries are energy-weighted averages over a band, so the single-frequency model is an approximation. Searched over the same weights as the benefit test (a ≤ 0.95), its optimum is within 0.05 of the measured one for bands 2–9 (over a ≤ 0.99 the gap reaches 0.09); the two lowest bands sit near Λ = 0, where the error curve is flat and the summary model is ill-conditioned. Dashed vertical line: the weight chosen from the observations alone (assuming b = 0).</p>`
      : '<p class="small muted">Click the map to move the current point. The curve is the exact closed form, so the optimum may lie far from where the local criterion is evaluated.</p>';
  }
  window.addEventListener('themechange', draw);
  draw();
}
