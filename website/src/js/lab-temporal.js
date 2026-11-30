// Temporal statistics laboratory (educational simulation, fixed seed): x_t = g + b + n_t with AR(1)/AR(2) random texture,
// recursion s_t = (1−a) x_t + a h s_{t−1} (scene-aligned, real transport amplitude h). Sample statistics vs closed forms
// (Eq. 16 kept incoherent energy, Eq. 21 temporal error, Eq. 19 error to the truth, Eq. 10 joint response).
import * as N from './numerics.js';
import { chart, legend, slider, seg, fmt } from './plot.js';

const T = 4000, SHOW = 160, BURN = 400;

export function mount(root) {
  const controls = root.querySelector('.controls'), main = root.querySelector('.lab-main');
  main.innerHTML = '';
  const P = { g: 1, b: 0.4, sigma: 0.6, model: 'ar1', rho: 0.6, phi1: 0.9, phi2: -0.3, a: 0.8, h: 0.95, seed: 7 };
  const gt = (t) => { const d = document.createElement('p'); d.className = 'group-title'; d.textContent = t; controls.appendChild(d); };
  gt('Texture model');
  slider(controls, { id: 'tm-g', label: 'True texture g', min: 0, max: 2, step: 0.05, value: P.g, format: (v) => v.toFixed(2), onInput: (v) => { P.g = v; run(); } });
  slider(controls, { id: 'tm-b', label: 'Persistent bias b', min: -1.5, max: 1.5, step: 0.05, value: P.b, format: (v) => v.toFixed(2), hint: 'stable hallucination, the same every frame', onInput: (v) => { P.b = v; run(); } });
  slider(controls, { id: 'tm-s', label: 'Random texture σ', min: 0, max: 1.5, step: 0.05, value: P.sigma, format: (v) => v.toFixed(2), onInput: (v) => { P.sigma = v; run(); } });
  const ms = seg(controls, { label: 'Temporal model', options: [['iid', 'i.i.d.'], ['ar1', 'AR(1)'], ['ar2', 'AR(2)']], value: P.model, onChange: (v) => { P.model = v; vis(); run(); } });
  const sRho = slider(controls, { id: 'tm-rho', label: 'AR(1) correlation ρ', min: -0.95, max: 0.98, step: 0.01, value: P.rho, format: (v) => v.toFixed(2), onInput: (v) => { P.rho = v; run(); } });
  const sP1 = slider(controls, { id: 'tm-p1', label: 'AR(2) φ₁', min: -1.9, max: 1.9, step: 0.01, value: P.phi1, format: (v) => v.toFixed(2), onInput: (v) => { P.phi1 = v; run(); } });
  const sP2 = slider(controls, { id: 'tm-p2', label: 'AR(2) φ₂', min: -0.95, max: 0.95, step: 0.01, value: P.phi2, format: (v) => v.toFixed(2), hint: 'stationary iff |φ₂| < 1, φ₁ + φ₂ < 1, φ₂ − φ₁ < 1', onInput: (v) => { P.phi2 = v; run(); } });
  gt('Propagation');
  slider(controls, { id: 'tm-a', label: 'Weight a', min: 0, max: 0.98, step: 0.01, value: P.a, format: (v) => v.toFixed(2), onInput: (v) => { P.a = v; run(); } });
  slider(controls, { id: 'tm-h', label: 'Transport amplitude h', min: 0.5, max: 1, step: 0.01, value: P.h, format: (v) => v.toFixed(2), hint: 'real |Ĥ| at this frequency (1 = exact)', onInput: (v) => { P.h = v; run(); } });
  const rb = document.createElement('div'); rb.className = 'btn-row';
  rb.innerHTML = '<button class="icon-btn" type="button" data-r>New random draw</button><button class="icon-btn" type="button" data-z>Reset seed</button>';
  controls.appendChild(rb);
  rb.querySelector('[data-r]').addEventListener('click', () => { P.seed += 1; run(); });
  rb.querySelector('[data-z]').addEventListener('click', () => { P.seed = 7; run(); });
  function vis() {
    sRho.wrap.hidden = P.model !== 'ar1'; sP1.wrap.hidden = sP2.wrap.hidden = P.model !== 'ar2';
  }
  vis();

  const status = document.createElement('div'); main.appendChild(status);
  const grid = document.createElement('div'); grid.className = 'chart-grid'; main.appendChild(grid);
  const table = document.createElement('div'); main.appendChild(table);

  function coeffs() {
    if (P.model === 'iid') return [0, 0];
    if (P.model === 'ar1') return [P.rho, 0];
    return [P.phi1, P.phi2];
  }
  function run() {
    const [p1, p2] = coeffs();
    grid.innerHTML = ''; table.innerHTML = '';
    if (!N.ar2Stationary(p1, p2)) {
      status.innerHTML = '<div class="callout negative"><p class="callout-title">Not stationary</p><p>These AR(2) coefficients violate |φ₂| &lt; 1, φ₁ + φ₂ &lt; 1, φ₂ − φ₁ &lt; 1; the process has no stationary variance and the closed forms do not apply.</p></div>';
      return;
    }
    status.innerHTML = '';
    // innovation variance for Var(n) = σ²
    const varFactor = P.model === 'ar2' ? (1 - p2) / ((1 + p2) * ((1 - p2) ** 2 - p1 * p1)) : 1 / (1 - p1 * p1);
    const se = P.sigma / Math.sqrt(varFactor);
    const rnd = N.mulberry32(P.seed);
    const n = new Float64Array(T + BURN), x = new Float64Array(T), s = new Float64Array(T);
    for (let t = 2; t < T + BURN; t++) n[t] = p1 * n[t - 1] + p2 * n[t - 2] + se * N.gaussian(rnd);
    const nn = n.subarray(BURN);
    const R = (1 - P.a) / (1 - P.a * P.h), coh = R * (P.g + P.b);
    for (let t = 0; t < T; t++) {
      x[t] = P.g + P.b + nn[t];
      s[t] = t === 0 ? coh + (1 - P.a) * nn[0] : (1 - P.a) * x[t] + P.a * P.h * s[t - 1];
    }
    // statistics (skip the transient)
    const w0 = 200;
    let vNu = 0, eT = 0, eG = 0, vN = 0, eTn = 0;
    for (let t = w0; t < T; t++) {
      const nu = s[t] - coh, nu1 = s[t - 1] - coh;
      vNu += nu * nu; eT += (nu - nu1) ** 2; eG += (s[t] - P.g) ** 2; vN += nn[t] ** 2; eTn += (nn[t] - nn[t - 1]) ** 2;
    }
    const m = T - w0; vNu /= m; eT /= m; eG /= m; vN /= m; eTn /= m;
    const L = 600, acf = N.ar2Acf(p1, p2, L);
    const s2 = P.sigma ** 2;
    const Vth = s2 * N.keptIncoherent(P.a, P.h, acf), Viid = s2 * N.keptIncoherent(P.a, P.h, new Float64Array(L + 1).fill(0).map((_, i) => (i ? 0 : 1)));
    const Eth = s2 * N.tempError(P.a, P.h, acf);
    const errTh = ((R - 1) * P.g + R * P.b) ** 2 + Vth, err0 = P.b ** 2 + s2;

    // 1) time series
    {
      const b = document.createElement('div'); grid.appendChild(b);
      b.innerHTML = `<p class="chart-title">One frequency over time</p><p class="chart-sub">first ${SHOW} frames after burn-in · seed ${P.seed}</p>`;
      const lo = Math.min(P.g + P.b, P.g, 0) - 3 * P.sigma - 0.2, hi = Math.max(P.g + P.b, P.g) + 3 * P.sigma + 0.2;
      const c = chart(b, { width: 420, height: 240, x: { domain: [0, SHOW], label: 'frame t' }, y: { domain: [lo, hi], label: 'value' } });
      const ts = (arr) => Array.from({ length: SHOW }, (_, t) => [t, arr[t + w0]]);
      c.line(ts(x), { key: 'generator', width: 1.2 });
      c.line(ts(s), { key: 'bilinear' });
      c.line([[0, P.g], [SHOW, P.g]], { key: 'gt' });
      c.line([[0, coh], [SHOW, coh]], { key: 'bilinear', dash: '4 4', width: 1.2 });
      c.hover([{ key: 'generator', label: 'generated x_t', at: (t) => x[Math.round(t) + w0] }, { key: 'bilinear', label: 'propagated s_t', at: (t) => s[Math.round(t) + w0] }, { key: 'gt', label: 'truth g', at: () => P.g }],
        { title: (t) => `frame ${Math.round(t)}`, snap: Math.round });
      legend(b, [{ key: 'gt', label: 'truth g' }, { key: 'generator', label: 'generated x_t = g + b + n_t' }, { key: 'bilinear', label: 'propagated s_t' }, { key: 'bilinear', dash: '4 4', label: 'steady coherent R(g + b)' }]);
    }
    // 2) ACF
    {
      const b = document.createElement('div'); grid.appendChild(b);
      b.innerHTML = '<p class="chart-title">Autocorrelation of the random texture</p><p class="chart-sub">sample (dots) vs model (line)</p>';
      const lags = 30, sample = [];
      for (let d = 0; d <= lags; d++) { let c0 = 0; for (let t = d; t < T; t++) c0 += nn[t] * nn[t - d]; sample.push([d, c0 / (T - d) / vN]); }
      const c = chart(b, { width: 420, height: 240, x: { domain: [0, lags], label: 'lag d (frames)' }, y: { domain: [-1, 1], label: 'C(d)/C(0)' } });
      c.hline(0);
      c.line(Array.from({ length: lags + 1 }, (_, d) => [d, acf[d]]), { key: 'bfecc' });
      c.dots(sample, { key: 'bfecc', r: 3 });
      c.hover([{ key: 'bfecc', label: 'model', at: (d) => acf[Math.round(d)] }, { key: 'bfecc', dash: '1 3', label: 'sample', at: (d) => sample[Math.round(d)]?.[1] }], { title: (d) => `lag ${Math.round(d)}`, snap: Math.round });
    }
    // 3) temporal power spectrum: input random texture vs output, theory |G(ν)|² S_n(ν)
    {
      const b = document.createElement('div'); grid.appendChild(b);
      b.innerHTML = '<p class="chart-title">Temporal power spectrum</p><p class="chart-sub">lines: model; dots: periodogram averaged over 256-frame segments</p>';
      const nus = Array.from({ length: 129 }, (_, i) => (Math.PI * i) / 128);
      const Sn = (nu) => { const re = 1 - p1 * Math.cos(nu) - p2 * Math.cos(2 * nu), im = p1 * Math.sin(nu) + p2 * Math.sin(2 * nu); return (se * se) / (re * re + im * im); };
      const G2 = (nu) => { const re = 1 - P.a * P.h * Math.cos(nu), im = P.a * P.h * Math.sin(nu); return (1 - P.a) ** 2 / (re * re + im * im); };
      const per = (arr) => {
        const seg = 256, K = Math.floor((T - w0) / seg), acc = new Float64Array(seg / 2 + 1);
        for (let k = 0; k < K; k++) {
          const re = new Float64Array(seg), im = new Float64Array(seg);
          for (let i = 0; i < seg; i++) re[i] = arr[w0 + k * seg + i];
          N.fft(re, im);
          for (let i = 0; i <= seg / 2; i++) acc[i] += (re[i] ** 2 + im[i] ** 2) / seg / K;
        }
        return Array.from(acc, (v, i) => [(2 * Math.PI * i) / 256, v]).filter((_, i) => i % 4 === 2);
      };
      const nu_ = Float64Array.from(s, (v) => v - coh);
      const allY = nus.map((v) => Sn(v));
      const c = chart(b, { width: 420, height: 240, x: { domain: [0, Math.PI], label: 'temporal frequency ν', ticks: [0, Math.PI / 2, Math.PI], format: (v) => ['0', 'π/2', 'π'][Math.round((v / Math.PI) * 2)] }, y: { domain: [Math.max(1e-4, Math.min(...allY.map((v, i) => v * G2(nus[i]))) / 2), Math.max(...allY) * 3], type: 'log', label: 'power' } });
      c.line(nus.map((v) => [v, Sn(v)]), { key: 'generator' });
      c.line(nus.map((v) => [v, G2(v) * Sn(v)]), { key: 'bilinear' });
      c.dots(per(nn.map((v) => v)), { key: 'generator', r: 2.5 });
      c.dots(per(nu_), { key: 'bilinear', r: 2.5 });
      c.hover([{ key: 'generator', label: 'input S_n(ν)', at: Sn }, { key: 'bilinear', label: 'output |G(ν)|² S_n(ν)', at: (v) => G2(v) * Sn(v) }], { title: (v) => `ν = ${(v / Math.PI).toFixed(3)}π`, format: (v) => v.toExponential(2) });
      legend(b, [{ key: 'generator', label: 'random input texture' }, { key: 'bilinear', label: 'after recursion (joint response G, Eq. 10)' }]);
    }
    table.innerHTML = `<div class="table-wrap"><table class="data"><thead><tr><th class="l" scope="col">Steady-state quantity</th><th scope="col">simulation</th><th scope="col">closed form</th><th scope="col">i.i.d. law</th></tr></thead><tbody>
      <tr><td class="l">kept incoherent energy E|ν|² (Eq. 16)</td><td>${fmt(vNu, 4)}</td><td>${fmt(Vth, 4)}</td><td>${fmt(Viid, 4)}</td></tr>
      <tr><td class="l">temporal error E|ν_t − ν_{t−1}|² (Eq. 21)</td><td>${fmt(eT, 4)}</td><td>${fmt(Eth, 4)}</td><td>—</td></tr>
      <tr><td class="l">error to the truth E|s − g|² (Eq. 19)</td><td>${fmt(eG, 4)}</td><td>${fmt(errTh, 4)}</td><td>—</td></tr>
      <tr><td class="l">same without propagation, |b|² + σ²</td><td>—</td><td>${fmt(err0, 4)}</td><td>—</td></tr>
      </tbody><caption>Simulation: ${T - w0} frames after a ${w0}-frame transient, so sample values scatter around the closed forms. With h &lt; 1 the
      random texture is transported with the same amplitude, x = a·h in Eq. (16). Propagation ${errTh < err0 ? 'lowers' : 'raises'} the error to the truth here
      (${fmt(errTh, 3)} vs ${fmt(err0, 3)}).</caption></table></div>`;
  }
  run();
}
