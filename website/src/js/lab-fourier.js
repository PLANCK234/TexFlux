// Fourier laboratory: kernel weights, relative response Ĥ = q e^{iφ}, repeated response |Ĥ|^N and the recursive steady
// state |R| (Proposition 2), for the kernels of the paper. Linked frequency marker across all panels.
import * as N from './numerics.js';
import { chart, legend, slider, METHOD, fmt } from './plot.js';

const CURVES = {
  bilinear: { label: 'Bilinear', kernel: 'bilinear', scheme: 'plain' },
  bfecc: { label: 'BFECC (bilinear, linear)', kernel: 'bilinear', scheme: 'bfecc', style: 'bfecc' },
  cubic: { label: 'OpenCV cubic', kernel: 'cubic', scheme: 'plain' },
  catmull: { label: 'Catmull–Rom', kernel: 'catmull', scheme: 'plain' },
  cubic_mc: { label: 'Moment-corrected cubic', kernel: 'cubic_mc', scheme: 'plain' },
  lanczos: { label: 'Lanczos-4', kernel: 'lanczos', scheme: 'plain' },
  lanczos_mc: { label: 'Moment-corrected Lanczos-4', kernel: 'lanczos_mc', scheme: 'plain' },
  nearest: { label: 'Nearest', kernel: 'nearest', scheme: 'plain' },
};
const OM = Array.from({ length: 241 }, (_, i) => (Math.PI * i) / 240);

export function mount(root) {
  const controls = root.querySelector('.controls'), main = root.querySelector('.lab-main');
  main.innerHTML = '';
  const P = { d: 0.3, N: 8, a: 0.8, on: ['bilinear', 'bfecc', 'cubic', 'lanczos'], omega: Math.PI / 4 };
  slider(controls, { id: 'lf-d', label: 'Sub-pixel displacement δ', min: 0, max: 0.99, step: 0.01, value: P.d, format: (v) => `${v.toFixed(2)} px`, onInput: (v) => { P.d = v; draw(); } });
  slider(controls, { id: 'lf-n', label: 'Repeated steps N', min: 1, max: 64, step: 1, value: P.N, format: String, onInput: (v) => { P.N = v; draw(); } });
  slider(controls, { id: 'lf-a', label: 'Recursion weight a', min: 0, max: 0.98, step: 0.01, value: P.a, format: (v) => v.toFixed(2), hint: 'steady state R of Proposition 2', onInput: (v) => { P.a = v; draw(); } });
  const om = slider(controls, { id: 'lf-w', label: 'Marked frequency ω', min: 0.01, max: 1, step: 0.01, value: 0.25, format: (v) => `${v.toFixed(2)}π · period ${(2 / v).toFixed(1)} px`, onInput: (v) => { P.omega = v * Math.PI; mark(); } });
  const gt = document.createElement('p'); gt.className = 'group-title'; gt.textContent = 'Kernels'; controls.appendChild(gt);
  const ml = document.createElement('div'); ml.className = 'method-list';
  ml.innerHTML = Object.entries(CURVES).map(([k, c]) => `<label class="check"><input type="checkbox" value="${k}" ${P.on.includes(k) ? 'checked' : ''}>
    <svg width="18" height="8" aria-hidden="true"><line x1="1" y1="4" x2="17" y2="4" style="stroke:${METHOD[k].color};stroke-width:2.4;stroke-dasharray:${METHOD[k].dash}"/></svg>${c.label}</label>`).join('');
  controls.appendChild(ml);
  ml.addEventListener('change', () => { P.on = [...ml.querySelectorAll('input:checked')].map((x) => x.value); draw(); });

  const grid = document.createElement('div'); grid.className = 'chart-grid'; main.appendChild(grid);
  const leg = document.createElement('div'); main.appendChild(leg);
  const table = document.createElement('div'); main.appendChild(table);
  let charts = [];

  const H = (k, w) => N.schemeResponse(CURVES[k].kernel, CURVES[k].scheme, P.d, w);
  function box(title, sub) {
    const b = document.createElement('div'); b.innerHTML = `<p class="chart-title">${title}</p><p class="chart-sub">${sub}</p>`; grid.appendChild(b); return b;
  }
  function draw() {
    grid.innerHTML = ''; leg.innerHTML = ''; charts = [];
    const on = P.on;
    // 1 kernel weights (stems)
    {
      const b = box('Kernel weights w<sub>k</sub>(δ)', 'taps at k; sampling position n − δ');
      const c = chart(b, { width: 360, height: 220, x: { domain: [-3.6, 4.6], label: 'tap k', ticks: [-3, -2, -1, 0, 1, 2, 3, 4] }, y: { domain: [-0.2, 1.05], label: 'weight' } });
      c.hline(0, 'ref');
      on.filter((k) => CURVES[k].scheme === 'plain').forEach((k, j, arr) => {
        const { ks, w } = N.KERNELS[CURVES[k].kernel].weights(P.d), off = (j - (arr.length - 1) / 2) * 0.12;
        ks.forEach((kk, i) => c.line([[kk + off, 0], [kk + off, w[i]]], { key: k }));
        c.dots(ks.map((kk, i) => [kk + off, w[i], { title: `${CURVES[k].label}: w(${kk}) = ${w[i].toFixed(4)}` }]), { key: k, r: 3.5 });
      });
      charts.push({ c, kind: 'k' });
    }
    const mkF = (title, sub, ydom, f, ylab, fmtv) => {
      const b = box(title, sub);
      const vals = on.flatMap((k) => OM.map((w) => f(k, w))).filter(Number.isFinite);
      if (ydom[0] >= 0) ydom = [0, Math.min(3, Math.max(ydom[1], Math.max(...vals) * 1.05))];
      else { const m = Math.min(Math.PI, Math.max(ydom[1], ...vals.map(Math.abs)) * 1.05); ydom = [-m, m]; }
      const c = chart(b, { width: 360, height: 220, x: { domain: [0, Math.PI], label: 'ω (rad/px)', ticks: [0, Math.PI / 4, Math.PI / 2, 3 * Math.PI / 4, Math.PI], format: (v) => ['0', 'π/4', 'π/2', '3π/4', 'π'][Math.round((v / Math.PI) * 4)] }, y: { domain: ydom, label: ylab } });
      on.forEach((k) => c.line(OM.map((w) => [w, f(k, w)]), { key: k }));
      const marker = c.vline(P.omega, 'crosshair');
      c.hover(on.map((k) => ({ key: k, label: CURVES[k].label, at: (w) => f(k, w) })), { title: (w) => `ω = ${(w / Math.PI).toFixed(3)}π`, format: fmtv, onMove: (w) => { P.omega = w; om.set(w / Math.PI); mark(); } });
      charts.push({ c, marker, kind: 'f' });
      return c;
    };
    const amp = mkF('Amplitude q = |Ĥ(ω)|', 'one step; 1 = exact; > 1 amplifies', [0, 1.1], (k, w) => N.C.abs(H(k, w)), 'q', (v) => v.toFixed(4));
    amp.hline(1);
    mkF('Phase error φ = arg Ĥ(ω)', 'one step; 0 = exact position', [-0.6, 0.6], (k, w) => N.C.arg(H(k, w)), 'φ (rad)', (v) => v.toFixed(4)).hline(0);
    mkF(`Repeated transport |Ĥ|<sup>${P.N}</sup>`, `${P.N} pure transport steps`, [0, 1.1], (k, w) => N.C.abs(H(k, w)) ** P.N, `|Ĥ|^N`, (v) => v.toFixed(4)).hline(1);
    mkF(`Steady state |R(ω)|, a = ${P.a.toFixed(2)}`, 'Proposition 2: coherent gain of the recursion', [0, 1.1], (k, w) => N.C.abs(N.steadyR(P.a, H(k, w))), '|R|', (v) => v.toFixed(4)).hline(1);
    legend(leg, on.map((k) => ({ key: k, label: CURVES[k].label })));
    mark();
  }
  function mark() {
    for (const ch of charts) if (ch.marker) { const x = ch.c.x(P.omega); ch.marker.setAttribute('x1', x); ch.marker.setAttribute('x2', x); }
    const rows = P.on.map((k) => {
      const h = H(k, P.omega), cur = CURVES[k];
      const m = N.moments(cur.kernel, P.d), sumAbs = N.KERNELS[cur.kernel].weights(P.d).w.reduce((p, v) => p + Math.abs(v), 0);
      const R = N.steadyR(P.a, h);
      return `<tr><td class="l">${cur.label}</td><td>${fmt(N.C.abs(h), 4)}</td><td>${fmt(N.C.arg(h), 4)}</td><td>${fmt(N.C.abs(h) ** P.N, 4)}</td><td>${fmt(N.C.abs(R), 4)}</td>
        <td>${cur.scheme === 'plain' ? fmt(m.M1 - P.d, 4) : '—'}</td><td>${cur.scheme === 'plain' ? fmt(sumAbs, 3) : '—'}</td></tr>`;
    }).join('');
    table.innerHTML = `<div class="table-wrap"><table class="data"><thead><tr><th class="l" scope="col">At ω = ${(P.omega / Math.PI).toFixed(3)}π, δ = ${P.d.toFixed(2)}</th>
      <th scope="col">q</th><th scope="col">φ (rad)</th><th scope="col">q<sup>N</sup></th><th scope="col">|R|</th><th scope="col">M₁ − δ (px)</th><th scope="col">Σ|w<sub>k</sub>|</th></tr></thead>
      <tbody>${rows}</tbody><caption>BFECC row: linear scheme without limiter, B̂ = Ĥ(3 − |Ĥ|²)/2 (Proposition B.1); its moments are not those of a single kernel.
      OpenCV's cubic at δ = 0.5 and period 8 (ω = π/4) has q &gt; 1 (Proposition 1, item 4).</caption></table></div>`;
  }
  draw();
}
