// Convergence paradox (E7, E7b): measured RMS error vs grid size at fixed CFL, log–log, with reference slopes.
import { chart, legend, METHOD, loadJSON, fmt } from './plot.js';

const E7 = { bilinear: 'bilinear', cubic: 'cubic', 'Lanczos-4': 'lanczos', 'BFECC bilinear': 'bfecc_lin', 'BFECC bilinear + limiter': 'bfecc', 'BFECC cubic': 'bfecc_cubic', 'MacCormack + limiter': 'maccormack', 'OGWM (centred)': 'ogwm' };
const E7L = { bilinear: 'Bilinear', cubic: 'OpenCV cubic', 'Lanczos-4': 'Lanczos-4', 'BFECC bilinear': 'BFECC (no limiter)', 'BFECC bilinear + limiter': 'BFECC + limiter', 'BFECC cubic': 'Cubic BFECC', 'MacCormack + limiter': 'MacCormack + limiter', 'OGWM (centred)': 'OGWM (centred)' };
const E7B = { 'keys(-0.75)': ['cubic', 'Keys A = −0.75 (OpenCV cubic)'], 'keys(-0.5)': ['catmull', 'Catmull–Rom'], lanczos4: ['lanczos', 'Lanczos-4'], 'keys(-0.75)_mc': ['cubic_mc', 'Moment-corrected cubic'], 'lanczos4_mc': ['lanczos_mc', 'Moment-corrected Lanczos-4'], bilinear: ['bilinear', 'Bilinear'] };

function panel(parent, { title, sub, Ns, series, ydom }) {
  const b = document.createElement('div'); parent.appendChild(b);
  b.innerHTML = `<p class="chart-title">${title}</p><p class="chart-sub">${sub} · grey dashed: reference slopes of order 1 (shallow) and 2 (steep)</p>`;
  const c = chart(b, { width: 520, height: 320, x: { domain: [Ns[0], Ns.at(-1)], type: 'log2', label: 'grid size N (log)', format: String }, y: { domain: ydom, type: 'log', label: 'RMS error (log)' }, margin: { left: 58, right: 16 } });
  // reference slopes through a common anchor
  const x0 = Ns[0], y0 = ydom[1] / 3;
  c.ref(Ns.map((n) => [n, y0 * (x0 / n)]));
  c.ref(Ns.map((n) => [n, y0 * (x0 / n) ** 2]));
  for (const s of series) {
    const pts = Ns.map((n, i) => [n, s.err[i]]);
    c.line(pts, { key: s.key }); c.dots(pts, { key: s.key, r: 3.5 });
  }
  c.hover(series.map((s) => ({ key: s.key, label: s.label, at: (n) => { const i = Ns.findIndex((q) => Math.abs(Math.log2(q / n)) < 0.5); return i >= 0 ? s.err[i] : NaN; } })),
    { title: (n) => `N = ${2 ** Math.round(Math.log2(n))}`, format: (v) => v.toExponential(2), snap: (n) => 2 ** Math.round(Math.log2(n)) });
  legend(b, series.map((s) => ({ key: s.key, label: `${s.label} · order ${s.order >= 0.3 ? s.order.toFixed(2) : '≈ 0'}` })));
}

export async function mount(root) {
  const main = root.querySelector('.lab-main');
  const d = await loadJSON('data/convergence.json');
  main.innerHTML = '';
  const grid = document.createElement('div'); grid.className = 'chart-grid'; grid.style.gridTemplateColumns = 'repeat(auto-fit, minmax(24rem, 1fr))'; main.appendChild(grid);
  const e7 = d.e7, e7b = d.e7b;
  const s7 = Object.keys(E7).filter((k) => e7.errors[k]).map((k) => ({ key: E7[k], label: E7L[k], err: e7.errors[k], order: e7.orders[k].at(-1) }));
  panel(grid, { title: 'Transport convergence · 2-D transports (OpenCV remap)', sub: `CFL (${e7.cfl.map((v) => v.toFixed(4)).join(', ')}), N/2 steps · last-pair order`, Ns: e7.N, series: s7, ydom: [1e-5, 2] });
  const s7b = Object.keys(E7B).map((k) => {
    const c = e7b.conv[`${k}@c=0.375`];
    return { key: E7B[k][0], label: E7B[k][1], err: c.errors, order: c.orders.at(-1) };
  });
  panel(grid, { title: 'Kernel moments · 1-D float64 reference kernels', sub: 'c = 0.375, D = 3/16 of the domain · last-pair order', Ns: e7b.N, series: s7b, ydom: [1e-7, 1] });
  const t = document.createElement('div');
  const mm = e7b.moments, g = e7b.max_gain;
  t.innerHTML = `<div class="table-wrap"><table class="data"><thead><tr><th class="l" scope="col">Kernel</th><th scope="col">max |M₁ − δ| (px)</th><th scope="col">max |M₀ − 1|</th><th scope="col">max gain q</th><th scope="col">order (last pair)</th></tr></thead><tbody>
    ${Object.keys(E7B).map((k) => `<tr><td class="l">${E7B[k][1]}</td><td>${fmt(mm[k].max_first_moment_defect, 4)}</td><td>${fmt(mm[k].max_zeroth_moment_defect, 1)}</td><td>${g[k].toFixed(4)}</td><td>${e7b.conv[`${k}@c=0.375`].orders.at(-1).toFixed(3)}</td></tr>`).join('')}
    </tbody><caption>Moment correction removes the defect (order 1 instead of 0) but leaves the gain above 1. Orders are log₂ of consecutive error ratios.
    <span class="source">source: texflux/results/theory/moments.json, convergence_order.json</span></caption></table></div>`;
  main.appendChild(t);
}
