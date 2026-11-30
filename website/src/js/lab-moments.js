// Moment defect (Proposition 1): requested vs effective displacement, and the grid-independent drift De/c.
// A smooth periodic bump is transported over a fixed physical distance D at fixed CFL number c on grids of size N; the
// measured position error (from the phase of the first Fourier harmonic) is compared with the prediction D·e/c.
import * as N from './numerics.js';
import { chart, legend, slider, seg, METHOD, fmt } from './plot.js';

const KS = { cubic: 'OpenCV cubic', lanczos: 'Lanczos-4', catmull: 'Catmull–Rom', bilinear: 'Bilinear', cubic_mc: 'Moment-corrected cubic', lanczos_mc: 'Moment-corrected Lanczos-4' };
const u0 = (x) => Math.exp(4 * (Math.cos(2 * Math.PI * (x - 0.25)) - 1));

function transportBump(kernel, n, c, D) {
  const K = Math.round((n * D) / c);
  let f = Float64Array.from({ length: n }, (_, i) => u0(i / n));
  for (let s = 0; s < K; s++) f = N.shift1d(f, kernel, c);
  // measured shift of the first harmonic relative to the exact solution (in pixels)
  let sr = 0, si = 0, rr = 0, ri = 0;
  for (let i = 0; i < n; i++) {
    const ang = (-2 * Math.PI * i) / n, ex = u0(i / n - (K * c) / n);
    sr += f[i] * Math.cos(ang); si += f[i] * Math.sin(ang); rr += ex * Math.cos(ang); ri += ex * Math.sin(ang);
  }
  const ratio = N.C.div({ re: sr, im: si }, { re: rr, im: ri });
  return { f, K, drift: -N.C.arg(ratio) / ((2 * Math.PI) / n), exact: (i) => u0(i / n - (K * c) / n) };
}

export function mount(root) {
  const controls = root.querySelector('.controls'), main = root.querySelector('.lab-main');
  main.innerHTML = '';
  const P = { kernel: 'cubic', c: 0.3, n: 64, D: 3 / 16 };
  const kSel = document.createElement('div'); kSel.className = 'ctl';
  kSel.innerHTML = `<label for="lm-k">Kernel</label><select id="lm-k">${Object.entries(KS).map(([k, l]) => `<option value="${k}">${l}</option>`).join('')}</select>`;
  controls.appendChild(kSel);
  kSel.querySelector('select').addEventListener('change', (e) => { P.kernel = e.target.value; draw(); });
  slider(controls, { id: 'lm-c', label: 'CFL number c = δ', min: 0.02, max: 0.98, step: 0.01, value: P.c, format: (v) => `${v.toFixed(2)} px/step`, onInput: (v) => { P.c = v; draw(); } });
  slider(controls, { id: 'lm-n', label: 'Grid size N', min: 5, max: 10, step: 1, value: 6, format: (v) => `${2 ** v} px`, hint: 'refining the grid at fixed c multiplies the number of steps', onInput: (v) => { P.n = 2 ** v; draw(); } });
  slider(controls, { id: 'lm-D', label: 'Physical displacement D', min: 0.05, max: 1, step: 0.01, value: P.D, format: (v) => `${v.toFixed(2)} domain`, onInput: (v) => { P.D = v; draw(); } });

  const read = document.createElement('div'); main.appendChild(read);
  const grid = document.createElement('div'); grid.className = 'chart-grid'; main.appendChild(grid);
  function draw() {
    grid.innerHTML = '';
    const mc = P.kernel === 'cubic' ? 'cubic_mc' : P.kernel === 'lanczos' ? 'lanczos_mc' : null;
    const shown = [P.kernel, ...(mc ? [mc] : [])];
    const m = N.moments(P.kernel, P.c), e = m.M1 - P.c;
    const sim = Object.fromEntries(shown.map((k) => [k, transportBump(k, P.n, P.c, P.D)]));
    const s = sim[P.kernel];
    read.innerHTML = `<div class="readouts">
      <div class="readout-cell"><div class="k">requested displacement δ</div><div class="v">${P.c.toFixed(3)}<small>px/step</small></div></div>
      <div class="readout-cell"><div class="k">effective displacement M₁</div><div class="v">${m.M1.toFixed(4)}<small>px/step</small></div></div>
      <div class="readout-cell"><div class="k">defect e = M₁ − δ</div><div class="v">${fmt(e, 4)}<small>px/step</small></div></div>
      <div class="readout-cell"><div class="k">steps K = N·D/c</div><div class="v">${s.K}</div></div>
      <div class="readout-cell"><div class="k">predicted drift De/c</div><div class="v">${fmt((P.D * e) / P.c * P.n, 3)}<small>px · ${fmt((P.D * e) / P.c, 4)} domain</small></div></div>
      <div class="readout-cell"><div class="k">measured drift</div><div class="v">${fmt(s.drift, 3)}<small>px · ${fmt(s.drift / P.n, 4)} domain</small></div></div></div>`;
    // 1) defect vs δ
    {
      const b = document.createElement('div'); grid.appendChild(b);
      b.innerHTML = '<p class="chart-title">First-moment defect per step</p><p class="chart-sub">M₁ − δ over δ ∈ [0, 1); dots: closed form Eq. (5) for Keys A = −0.75</p>';
      const ds = Array.from({ length: 101 }, (_, i) => i / 100);
      const ks = ['cubic', 'lanczos', 'catmull', 'cubic_mc', 'lanczos_mc'];
      const c = chart(b, { width: 380, height: 230, x: { domain: [0, 1], label: 'δ (px)' }, y: { domain: [-0.055, 0.055], label: 'M₁ − δ (px)' }, margin: { left: 62 } });
      c.hline(0);
      ks.forEach((k) => c.line(ds.map((d) => [d, N.moments(k, Math.min(d, 0.9999)).M1 - d]), { key: k }));
      c.dots(ds.filter((_, i) => i % 5 === 0).map((d) => [d, N.keysDefect(-0.75, d)]), { color: 'var(--m-cubic)', r: 2.5 });
      c.vline(P.c, 'crosshair');
      c.hover(ks.map((k) => ({ key: k, label: KS[k], at: (d) => N.moments(k, Math.min(Math.max(d, 0), 0.9999)).M1 - d })), { title: (d) => `δ = ${d.toFixed(3)}`, format: (v) => `${v.toFixed(4)} px` });
      legend(b, ks.map((k) => ({ key: k, label: KS[k] })));
    }
    // 2) the bump after K steps
    {
      const b = document.createElement('div'); grid.appendChild(b);
      b.innerHTML = `<p class="chart-title">After ${s.K} steps on a ${P.n}-pixel grid</p><p class="chart-sub">transported bump vs exact solution (dashed)</p>`;
      const xs = Array.from({ length: P.n }, (_, i) => i / P.n);
      const c = chart(b, { width: 380, height: 230, x: { domain: [0, 1], label: 'x (domain units)' }, y: { domain: [-0.15, 1.25], label: 'u' } });
      c.line(xs.map((x, i) => [x, s.exact(i)]), { key: 'exact' });
      shown.forEach((k) => c.line(xs.map((x, i) => [x, sim[k].f[i]]), { key: k }));
      legend(b, [{ key: 'exact', label: 'Exact' }, ...shown.map((k) => ({ key: k, label: `${KS[k]} (drift ${fmt(sim[k].drift / P.n, 4)})` }))]);
    }
    // 3) drift vs N (grid independence)
    {
      const b = document.createElement('div'); grid.appendChild(b);
      b.innerHTML = '<p class="chart-title">Drift does not shrink with the grid</p><p class="chart-sub">measured drift in domain units; dashed: De/c</p>';
      const Ns = [32, 64, 128, 256, 512, 1024];
      const ks = [P.kernel, ...(mc ? [mc] : []), 'bilinear'].filter((v, i, a) => a.indexOf(v) === i);
      const vals = Object.fromEntries(ks.map((k) => [k, Ns.map((n) => [n, transportBump(k, n, P.c, P.D).drift / n])]));
      const lim = Math.max(0.004, ...Object.values(vals).flat().map((p) => Math.abs(p[1]))) * 1.25;
      const c = chart(b, { width: 380, height: 230, x: { domain: [32, 1024], type: 'log2', label: 'grid size N', format: String }, y: { domain: [-lim, lim], label: 'drift (domain units)' }, margin: { left: 64 } });
      c.hline(0);
      c.line(Ns.map((n) => [n, (P.D * e) / P.c]), { color: METHOD[P.kernel].color, dash: '4 4', width: 1.5 });
      ks.forEach((k) => { c.line(vals[k], { key: k }); c.dots(vals[k], { key: k, r: 4 }); });
      c.hover(ks.map((k) => ({ key: k, label: KS[k], at: (n) => { const p = vals[k].find((q) => Math.abs(Math.log2(q[0] / n)) < 0.5); return p ? p[1] : NaN; } })), { title: (n) => `N = ${2 ** Math.round(Math.log2(n))}`, format: (v) => v.toFixed(5), snap: (n) => 2 ** Math.round(Math.log2(n)) });
      legend(b, ks.map((k) => ({ key: k, label: KS[k] })));
    }
  }
  draw();
}
