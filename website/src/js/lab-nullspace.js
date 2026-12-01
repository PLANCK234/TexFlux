// Non-identifiability (Theorem 1): two scenes g and g + u with D_t u = 0 for every frame give identical observations, so any
// estimate y (generator + controller, any function of the observations) has max(‖y−g‖², ‖y−g−u‖²) ≥ ‖u‖²/4.
// u = eigenvector of Σ_t D_tᵀ D_t with the smallest eigenvalue (exact null vector when the joint null space is non-empty).
import * as N from './numerics.js';
import { chart, legend, slider, fmt } from './plot.js';

const n = 64;
const g0 = Float64Array.from({ length: n }, (_, i) => 0.8 * Math.sin((2 * Math.PI * 2 * i) / n) + 0.45 * Math.sin((2 * Math.PI * 5 * i) / n + 1) + 0.25 * Math.cos((2 * Math.PI * 9 * i) / n));

export function mount(root) {
  const controls = root.querySelector('.controls'), main = root.querySelector('.lab-main');
  main.innerHTML = '';
  const P = { s: 4, sigma: 1.2, F: 1, same: false, amp: 1, lam: 0.5 };
  slider(controls, { id: 'ns-s', label: 'Down-sampling factor s', min: 1, max: 3, step: 1, value: 2, format: (v) => `${2 ** v}×`, onInput: (v) => { P.s = 2 ** v; solve(); } });
  slider(controls, { id: 'ns-b', label: 'Blur σ', min: 0.3, max: 3, step: 0.05, value: P.sigma, format: (v) => `${v.toFixed(2)} px`, onInput: (v) => { P.sigma = v; solve(); } });
  slider(controls, { id: 'ns-f', label: 'Frames', min: 1, max: 8, step: 1, value: P.F, format: String, hint: 'sub-pixel offsets t·s/F of the sampling grid', onInput: (v) => { P.F = v; solve(); } });
  const same = document.createElement('label'); same.className = 'check';
  same.innerHTML = '<input type="checkbox"> all frames at the same offset (no new information)';
  controls.appendChild(same);
  same.querySelector('input').addEventListener('change', (e) => { P.same = e.target.checked; solve(); });
  slider(controls, { id: 'ns-a', label: 'Hidden amplitude ‖u‖', min: 0.1, max: 3, step: 0.05, value: P.amp, format: (v) => v.toFixed(2), onInput: (v) => { P.amp = v; render(); } });
  slider(controls, { id: 'ns-l', label: 'Estimate y = g + λu', min: -0.5, max: 1.5, step: 0.01, value: P.lam, format: (v) => `λ = ${v.toFixed(2)}`, hint: 'any generator/controller output is the same function of identical observations', onInput: (v) => { P.lam = v; render(); } });

  const read = document.createElement('div'); main.appendChild(read);
  const grid = document.createElement('div'); grid.className = 'chart-grid'; main.appendChild(grid);
  let sol = null;

  function solve() {
    const offsets = Array.from({ length: P.F }, (_, t) => (P.same ? 0 : (t * P.s) / P.F));
    const D = N.degradationMatrix(n, P.s, P.sigma, offsets);
    const { values, vectors } = N.jacobiEigen(N.gram(D));
    const lmax = values.at(-1);
    // hidden texture: project a fixed high-frequency pattern onto the (near-)null space; if that space is empty, use the
    // least-observed direction (eigenvector of the smallest eigenvalue)
    const tex = Array.from({ length: n }, (_, i) => Math.cos((2 * Math.PI * 13 * i) / n) + 0.6 * Math.cos((2 * Math.PI * 21 * i) / n + 0.7) + 0.4 * Math.cos((2 * Math.PI * 27 * i) / n + 2));
    const nullIdx = values.map((v, i) => [v, i]).filter(([v]) => v < 1e-10 * lmax).map(([, i]) => i);
    let u1 = new Array(n).fill(0);
    for (const i of nullIdx) { const e = vectors[i], c = e.reduce((p, v, j) => p + v * tex[j], 0); for (let j = 0; j < n; j++) u1[j] += c * e[j]; }
    if (!nullIdx.length || Math.hypot(...u1) < 1e-9) u1 = vectors[0];
    const norm = Math.hypot(...u1);
    sol = { D, values, u1: u1.map((v) => v / norm), lmin: Math.max(0, values[0]), lmax, nullDim: values.filter((v) => v < 1e-10 * lmax).length, rows: D.length, offsets };
    render();
  }
  function render() {
    const u = sol.u1.map((v) => v * P.amp), gB = g0.map((v, i) => v + u[i]);
    const LA = N.matVec(sol.D, g0), LB = N.matVec(sol.D, gB);
    const dObs = Math.sqrt(LA.reduce((p, v, i) => p + (v - LB[i]) ** 2, 0));
    const uu = P.amp ** 2, eA = P.lam ** 2 * uu, eB = (1 - P.lam) ** 2 * uu;
    read.innerHTML = `<div class="readouts">
      <div class="readout-cell"><div class="k">observations</div><div class="v">${sol.rows}<small>rows for ${n} unknowns</small></div></div>
      <div class="readout-cell"><div class="k">joint null-space dimension</div><div class="v">${sol.nullDim}</div></div>
      <div class="readout-cell"><div class="k">‖L(g) − L(g + u)‖</div><div class="v">${fmt(dObs, 3)}<small>= √λ_min · ‖u‖</small></div></div>
      <div class="readout-cell"><div class="k">‖y − g‖² · ‖y − (g + u)‖²</div><div class="v">${fmt(eA, 3)} · ${fmt(eB, 3)}</div></div>
      <div class="readout-cell"><div class="k">worst case vs bound ‖u‖²/4</div><div class="v">${fmt(Math.max(eA, eB), 3)} ≥ ${fmt(uu / 4, 3)}</div></div></div>
      <p class="small ${sol.nullDim ? '' : 'muted'}">${sol.nullDim
        ? 'The joint null space is non-empty: the two scenes are <strong>exactly</strong> indistinguishable, and no estimate beats the bound. The best any rule can do is λ = ½.'
        : `The joint null space is empty for these frames: the closest pair of scenes differs in the observations by √λ_min·‖u‖ = ${fmt(dObs, 3)}, i.e. ${fmt(dObs / Math.sqrt(LA.reduce((p, v) => p + v * v, 0)) * 100, 2)}% of the observation norm. the noiseless case of Theorem 1 no longer applies; its noisy form still does, and the scenes remain practically ambiguous while this difference is small against the noise.`}</p>`;
    grid.innerHTML = '';
    const xs = Array.from({ length: n }, (_, i) => i);
    // 1) the two scenes
    {
      const b = document.createElement('div'); grid.appendChild(b);
      b.innerHTML = '<p class="chart-title">Two ground truths</p><p class="chart-sub">scene A = g, scene B = g + u, difference u</p>';
      const lim = Math.max(2.2, ...gB.map(Math.abs)) * 1.05;
      const c = chart(b, { width: 380, height: 230, x: { domain: [0, n - 1], label: 'pixel' }, y: { domain: [-lim, lim], label: 'intensity' } });
      c.hline(0);
      c.line(xs.map((i) => [i, g0[i]]), { key: 'gt' });
      c.line(xs.map((i) => [i, gB[i]]), { key: 'lanczos' });
      c.line(xs.map((i) => [i, u[i]]), { color: 'var(--error)', dash: '3 3', width: 1.5 });
      c.hover([{ key: 'gt', label: 'A: g', at: (x) => g0[Math.round(x)] }, { key: 'lanczos', label: 'B: g + u', at: (x) => gB[Math.round(x)] }, { color: 'var(--error)', dash: '3 3', label: 'u', at: (x) => u[Math.round(x)] }], { title: (x) => `pixel ${Math.round(x)}`, snap: Math.round });
      legend(b, [{ key: 'gt', label: 'A: g' }, { key: 'lanczos', label: 'B: g + u' }, { color: 'var(--error)', dash: '3 3', label: 'u (hidden difference)' }]);
    }
    // 2) observations of frame 1
    {
      const b = document.createElement('div'); grid.appendChild(b);
      const m = n / P.s;
      b.innerHTML = `<p class="chart-title">What the camera sees (frame 1)</p><p class="chart-sub">blur σ = ${P.sigma.toFixed(2)} px, every ${P.s}th sample${P.F > 1 ? `; ${P.F} frames in total` : ''}</p>`;
      const all = LA.slice(0, m).concat(LB.slice(0, m)), lim = Math.max(1, ...all.map(Math.abs)) * 1.2;
      const c = chart(b, { width: 380, height: 230, x: { domain: [0, n - 1], label: 'pixel' }, y: { domain: [-lim, lim], label: 'observed' } });
      c.hline(0);
      const pa = Array.from({ length: m }, (_, k) => [k * P.s + sol.offsets[0], LA[k]]), pb = Array.from({ length: m }, (_, k) => [k * P.s + sol.offsets[0], LB[k]]);
      c.line(pa, { key: 'gt', width: 1.5 });
      c.dots(pa, { key: 'gt', r: 5 });
      c.dots(pb, { key: 'lanczos', r: 2.5, shape: 'square' });
      legend(b, [{ key: 'gt', label: 'observation of A' }, { key: 'lanczos', label: 'observation of B' }]);
    }
    // 3) singular values
    {
      const b = document.createElement('div'); grid.appendChild(b);
      b.innerHTML = '<p class="chart-title">Singular values of the stacked operator</p><p class="chart-sub">√ eigenvalues of Σ D_tᵀD_t, descending (log)</p>';
      const sv = sol.values.map((v) => Math.sqrt(Math.max(v, 0))).reverse();
      const smax = sv[0], floor = smax * 1e-9;
      const c = chart(b, { width: 380, height: 230, x: { domain: [0, n - 1], label: 'index' }, y: { domain: [floor, smax * 2], type: 'log', label: 'σ_i' } });
      c.dots(sv.map((v, i) => [i, Math.max(v, floor * 1.0001), { color: v < smax * 1e-5 ? 'var(--error)' : 'var(--m-bilinear)', title: `σ_${i} = ${v.toExponential(2)}` }]), { r: 3 });
      legend(b, [{ color: 'var(--m-bilinear)', label: 'observed directions' }, { color: 'var(--error)', label: '≈ 0: invisible directions' }]);
    }
    // 4) worst-case error vs λ
    {
      const b = document.createElement('div'); grid.appendChild(b);
      b.innerHTML = '<p class="chart-title">Any estimate pays ‖u‖²/4 in the worst case</p><p class="chart-sub">errors of y = g + λu against both scenes</p>';
      const ls = Array.from({ length: 101 }, (_, i) => -0.5 + (2 * i) / 100);
      const c = chart(b, { width: 380, height: 230, x: { domain: [-0.5, 1.5], label: 'λ' }, y: { domain: [0, 2.3 * uu], label: 'squared error' } });
      c.line(ls.map((l) => [l, l * l * uu]), { key: 'gt' });
      c.line(ls.map((l) => [l, (1 - l) ** 2 * uu]), { key: 'lanczos' });
      c.line(ls.map((l) => [l, Math.max(l * l, (1 - l) ** 2) * uu]), { color: 'var(--ink)', width: 1, dash: '2 2' });
      c.line([[-0.5, uu / 4], [1.5, uu / 4]], { color: 'var(--error)', dash: '5 3', width: 1.5 });
      c.dots([[P.lam, Math.max(eA, eB)]], { color: 'var(--ink)', r: 5 });
      c.hover([{ key: 'gt', label: '‖y − g‖²', at: (l) => l * l * uu }, { key: 'lanczos', label: '‖y − (g+u)‖²', at: (l) => (1 - l) ** 2 * uu }, { color: 'var(--error)', dash: '5 3', label: 'bound ‖u‖²/4', at: () => uu / 4 }], { title: (l) => `λ = ${l.toFixed(2)}` });
      legend(b, [{ key: 'gt', label: 'error if the truth is A' }, { key: 'lanczos', label: 'error if the truth is B' }, { color: 'var(--error)', dash: '5 3', label: 'lower bound ‖u‖²/4' }]);
    }
  }
  solve();
}
