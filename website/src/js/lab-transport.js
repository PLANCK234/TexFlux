// Transport laboratory: real interpolation on a periodic grid, compared with the exact Fourier shift.
// Recursion s_t = (1−a) x_t + a T(s_{t−1}), x_t = exact translate of the texture (+ optional fresh random texture), s_0 = x_0.
import * as N from './numerics.js';
import { chart, legend, slider, seg, METHOD, fmt, cssColor, hexToRgb, reducedMotion } from './plot.js';

const OPS = {
  nearest: { label: 'Nearest', style: 'nearest', op: { kernel: 'nearest', scheme: 'plain' } },
  bilinear: { label: 'Bilinear', style: 'bilinear', op: { kernel: 'bilinear', scheme: 'plain' } },
  bfecc: { label: 'BFECC (bilinear)', style: 'bfecc', op: { kernel: 'bilinear', scheme: 'bfecc', limiter: true }, lim: true },
  maccormack: { label: 'MacCormack (bilinear)', style: 'maccormack', op: { kernel: 'bilinear', scheme: 'maccormack', limiter: true }, lim: true },
  cubic: { label: 'OpenCV cubic', style: 'cubic', op: { kernel: 'cubic', scheme: 'plain' } },
  catmull: { label: 'Catmull–Rom', style: 'catmull', op: { kernel: 'catmull', scheme: 'plain' } },
  cubic_mc: { label: 'Moment-corrected cubic', style: 'cubic_mc', op: { kernel: 'cubic_mc', scheme: 'plain' } },
  lanczos: { label: 'Lanczos-4', style: 'lanczos', op: { kernel: 'lanczos', scheme: 'plain' } },
  lanczos_mc: { label: 'Moment-corrected Lanczos-4', style: 'lanczos_mc', op: { kernel: 'lanczos_mc', scheme: 'plain' } },
  none: { label: 'No propagation', style: 'none', op: null },
};
const TEXTURES = [['grating', 'Grating'], ['checker', 'Checkerboard'], ['pulse', 'Gaussian pulse'], ['random', 'Random texture'], ['multi', 'Multi-frequency'], ['patch', 'Real patch']];

function texture(kind, n, k, patch) {
  const f = new Float64Array(n * n), w = (2 * Math.PI * k) / n;
  const rnd = N.mulberry32(12345);
  const waves = kind === 'random' ? Array.from({ length: 48 }, () => {
    let kx, ky; do { kx = Math.round((rnd() * 2 - 1) * k); ky = Math.round((rnd() * 2 - 1) * k); } while (!kx && !ky);
    return [kx, ky, rnd() * 2 * Math.PI, 0.4 + rnd()];
  }) : null;
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    let v;
    switch (kind) {
      case 'grating': v = Math.cos(w * x); break;
      case 'checker': v = Math.sign(Math.cos(w * x + 1e-9)) * Math.sign(Math.cos(w * y + 1e-9)); break;
      case 'pulse': { const dx = Math.min(Math.abs(x - n / 2), n - Math.abs(x - n / 2)), dy = Math.min(Math.abs(y - n / 2), n - Math.abs(y - n / 2)), s = n / (2 * k); v = 2 * Math.exp(-(dx * dx + dy * dy) / (2 * s * s)) - 1; break; }
      case 'random': v = waves.reduce((p, [kx, ky, ph, am]) => p + am * Math.cos((2 * Math.PI * (kx * x + ky * y)) / n + ph), 0) / 6; break;
      case 'multi': v = 0.6 * Math.cos(w * x) + 0.35 * Math.cos(2 * w * x + 1) + 0.35 * Math.cos(w * y + 0.5 * w * x); break;
      case 'patch': v = (patch[y * 128 + x] - 128) / 100; break;
      default: v = 0;
    }
    f[y * n + x] = 128 + 100 * Math.max(-1.27, Math.min(1.27, v));
  }
  return f;
}

export async function mount(root) {
  const controls = root.querySelector('.controls'), main = root.querySelector('.lab-main');
  main.innerHTML = '';
  // real patch (luminance)
  const img = new Image(); img.src = root.dataset.patch; await img.decode();
  const pc = document.createElement('canvas'); pc.width = pc.height = 128;
  const pg = pc.getContext('2d', { willReadFrequently: true }); pg.drawImage(img, 0, 0);
  const pd = pg.getImageData(0, 0, 128, 128).data, patch = new Float64Array(128 * 128);
  for (let i = 0; i < patch.length; i++) patch[i] = pd[4 * i];

  const P = { tex: 'grating', n: 64, k: 8, vx: 0.3, vy: 0, a: 1, noise: 0, maxSteps: 64, methods: ['bilinear', 'bfecc', 'cubic'], limiter: true };
  // ---------------------------------------------------------------- controls
  const g = (t) => { const d = document.createElement('p'); d.className = 'group-title'; d.textContent = t; controls.appendChild(d); };
  g('Texture');
  const texSel = document.createElement('div'); texSel.className = 'ctl';
  texSel.innerHTML = `<label for="lt-tex">Initial texture</label><select id="lt-tex">${TEXTURES.map(([v, t]) => `<option value="${v}">${t}</option>`).join('')}</select>`;
  controls.appendChild(texSel);
  const sk = slider(controls, { id: 'lt-k', label: 'Spatial frequency', min: 1, max: 31, step: 1, value: P.k, format: (v) => `ω = ${(2 * v / P.n).toFixed(3)}π`, hint: 'cycles across the grid: ω = 2πk/N', onInput: (v) => { P.k = v; reset(); } });
  const gridSeg = seg(controls, { label: 'Grid', options: [['64', '64²'], ['128', '128²']], value: '64', onChange: (v) => { P.n = +v; sk.input.max = P.n / 2 - 1; sk.set(Math.min(P.k, P.n / 2 - 1)); P.k = sk.value; reset(); } });
  g('Motion and recursion');
  slider(controls, { id: 'lt-vx', label: 'Velocity x (px/step)', min: -1.5, max: 1.5, step: 0.01, value: P.vx, format: (v) => v.toFixed(2), hint: 'fractional part δ sets the kernel weights', onInput: (v) => { P.vx = v; reset(); } });
  slider(controls, { id: 'lt-vy', label: 'Velocity y (px/step)', min: -1.5, max: 1.5, step: 0.01, value: P.vy, format: (v) => v.toFixed(2), onInput: (v) => { P.vy = v; reset(); } });
  slider(controls, { id: 'lt-a', label: 'Recursion weight a', min: 0, max: 1, step: 0.01, value: P.a, format: (v) => (v === 1 ? '1 · pure' : v.toFixed(2)), onInput: (v) => { P.a = v; reset(); } });
  slider(controls, { id: 'lt-noise', label: 'Random texture σ', min: 0, max: 40, step: 1, value: P.noise, format: (v) => `${v} grey levels`, hint: 'fresh i.i.d. texture added to each input frame', onInput: (v) => { P.noise = v; reset(); } });
  slider(controls, { id: 'lt-steps', label: 'Steps', min: 4, max: 256, step: 4, value: P.maxSteps, format: (v) => String(v), onInput: (v) => { P.maxSteps = v; reset(); } });
  g('Operators (up to 3)');
  const ml = document.createElement('div'); ml.className = 'method-list';
  ml.innerHTML = Object.entries(OPS).map(([k, o]) => `<label class="check"><input type="checkbox" value="${k}" ${P.methods.includes(k) ? 'checked' : ''}>
    <svg width="18" height="8" aria-hidden="true"><line x1="1" y1="4" x2="17" y2="4" style="stroke:${METHOD[o.style].color};stroke-width:2.4;stroke-dasharray:${METHOD[o.style].dash}"/></svg>${o.label}</label>`).join('');
  controls.appendChild(ml);
  const limBox = document.createElement('label'); limBox.className = 'check';
  limBox.innerHTML = '<input type="checkbox" checked> min–max limiter on BFECC / MacCormack';
  controls.appendChild(limBox);
  ml.addEventListener('change', (e) => {
    const on = [...ml.querySelectorAll('input:checked')].map((x) => x.value);
    if (on.length > 3) { e.target.checked = false; return; }
    if (!on.length) { e.target.checked = true; return; }
    P.methods = on; reset();
  });
  limBox.querySelector('input').addEventListener('change', (e) => { P.limiter = e.target.checked; reset(); });
  texSel.querySelector('select').addEventListener('change', (e) => {
    P.tex = e.target.value;
    if (P.tex === 'patch') { gridSeg.set('128'); P.n = 128; sk.wrap.style.opacity = 0.45; } else sk.wrap.style.opacity = 1;
    reset();
  });

  // ---------------------------------------------------------------- layout
  const bar = document.createElement('div'); bar.className = 'transport-bar'; bar.style.paddingTop = '0';
  bar.innerHTML = `<button class="icon-btn" data-a="play" aria-pressed="false">Play</button><button class="icon-btn" data-a="step">Step</button>
    <button class="icon-btn" data-a="reset">Reset</button><span class="frame-no" data-t></span>`;
  main.appendChild(bar);
  const panels = document.createElement('div'); panels.className = 'panel-grid'; main.appendChild(panels);
  const reads = document.createElement('div'); main.appendChild(reads);
  const charts = document.createElement('div'); charts.className = 'chart-grid'; charts.style.marginTop = '1rem'; main.appendChild(charts);
  const note = document.createElement('p'); note.className = 'small muted'; note.style.marginTop = '.6rem'; main.appendChild(note);

  let st = null, timer = null, playing = false;
  const rnd = { gen: null };
  function mkPanel(title, styleKey, sub) {
    const fig = document.createElement('figure'); fig.className = 'panel';
    fig.innerHTML = `<canvas></canvas><figcaption><b>${styleKey ? `<svg width="16" height="8" aria-hidden="true"><line x1="1" y1="4" x2="15" y2="4" style="stroke:${METHOD[styleKey].color};stroke-width:2.6;stroke-dasharray:${METHOD[styleKey].dash}"/></svg>` : ''}${title}</b>${sub || ''}</figcaption>`;
    panels.appendChild(fig);
    return fig.querySelector('canvas');
  }
  function gray(c, f, n) {
    c.width = c.height = n;
    const ctx = c.getContext('2d'), im = ctx.createImageData(n, n);
    for (let i = 0; i < n * n; i++) { const v = Math.max(0, Math.min(255, f[i])); im.data[4 * i] = im.data[4 * i + 1] = im.data[4 * i + 2] = v; im.data[4 * i + 3] = 255; }
    ctx.putImageData(im, 0, 0);
  }
  function diverging(c, d, n, scale) {
    c.width = c.height = n;
    const ctx = c.getContext('2d'), im = ctx.createImageData(n, n);
    const pos = hexToRgb(cssColor('--div-neg')), neg = hexToRgb(cssColor('--div-pos')), mid = hexToRgb(cssColor('--div-mid'));
    for (let i = 0; i < n * n; i++) {
      const t = Math.max(-1, Math.min(1, d[i] / scale)), col = t >= 0 ? pos : neg, u = Math.abs(t);
      for (let j = 0; j < 3; j++) im.data[4 * i + j] = mid[j] + (col[j] - mid[j]) * u;
      im.data[4 * i + 3] = 255;
    }
    ctx.putImageData(im, 0, 0);
  }
  function spectrum(c, f, n) {
    const S = N.fft2(f, n, n), out = new Float64Array(n * n);
    let mx = 0;
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
      const i = y * n + x, v = (x || y) ? Math.log10(1e-9 + Math.hypot(S.re[i], S.im[i])) : -Infinity;
      out[((y + n / 2) % n) * n + ((x + n / 2) % n)] = v; if (v > mx) mx = v;
    }
    c.width = c.height = n;
    const ctx = c.getContext('2d'), im = ctx.createImageData(n, n), lo = mx - 4, hi = hexToRgb(cssColor('--m-bilinear'));
    for (let i = 0; i < n * n; i++) {
      const t = Math.max(0, Math.min(1, (out[i] - lo) / (mx - lo)));
      for (let j = 0; j < 3; j++) im.data[4 * i + j] = 255 - (255 - hi[j]) * t * 1.05 > 0 ? 255 - (255 - hi[j]) * t : 0;
      im.data[4 * i + 3] = 255;
    }
    ctx.putImageData(im, 0, 0);
  }

  function dominantBin(f, n) {
    const S = N.fft2(f, n, n); let best = 1, bv = -1;
    for (let i = 1; i < n * n; i++) { const y = Math.floor(i / n), x = i % n; if (x > n / 2 || (y > n / 2)) continue; const p = S.re[i] ** 2 + S.im[i] ** 2; if (p > bv) { bv = p; best = i; } }
    return best;
  }

  function reset() {
    clearTimeout(timer);
    const n = P.n, f0 = texture(P.tex, n, Math.min(P.k, n / 2 - 1), patch);
    rnd.gen = N.mulberry32(2024);
    st = { t: 0, n, f0, ref: f0, x: f0, bin: dominantBin(f0, n), hist: {}, s: {} };
    for (const m of P.methods) { st.s[m] = f0; st.hist[m] = { err: [[0, 0]], en: [[0, 1]] }; }
    panels.innerHTML = '';
    st.cRef = mkPanel('Exact translation', 'exact', '<br>reference (Fourier shift)');
    st.cM = P.methods.map((m) => mkPanel(OPS[m].label, OPS[m].style, '<br><span data-sub></span>'));
    st.cErr = mkPanel(`Signed error: ${OPS[P.methods[0]].label}`, null, '<br>red = too bright, blue = too dark');
    st.cSpec = mkPanel(`|Fourier| (log): ${OPS[P.methods[0]].label}`, null, '<br>4 decades, centred');
    render();
  }
  function stepOnce() {
    if (st.t >= P.maxSteps) return false;
    const n = st.n, t = st.t + 1;
    st.ref = N.shiftExact2d(st.f0, n, n, P.vx * t, P.vy * t);
    let x = st.ref;
    if (P.noise > 0) { x = Float64Array.from(st.ref); for (let i = 0; i < x.length; i++) x[i] += P.noise * N.gaussian(rnd.gen); }
    for (const m of P.methods) {
      const o = OPS[m];
      if (!o.op) { st.s[m] = x; continue; }
      const T = N.transport2d(st.s[m], n, n, { ...o.op, limiter: o.lim ? P.limiter : false }, P.vx, P.vy);
      if (P.a >= 1) st.s[m] = T;
      else { const s = new Float64Array(n * n); for (let i = 0; i < s.length; i++) s[i] = (1 - P.a) * x[i] + P.a * T[i]; st.s[m] = s; }
    }
    st.t = t;
    return true;
  }
  function metrics(s) {
    const n = st.n, S = N.fft2(s, n, n), R = N.fft2(st.ref, n, n);
    let err = 0, nrm = 0, eS = 0, eR = 0;
    for (let i = 0; i < s.length; i++) { err += (s[i] - st.ref[i]) ** 2; nrm += (st.ref[i] - 128) ** 2; }
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
      const kx = x <= n / 2 ? x : x - n, ky = y <= n / 2 ? y : y - n; if (!kx && !ky) continue;
      const i = y * n + x; eS += S.re[i] ** 2 + S.im[i] ** 2; eR += R.re[i] ** 2 + R.im[i] ** 2;
    }
    const b = st.bin, ratio = N.C.div({ re: S.re[b], im: S.im[b] }, { re: R.re[b], im: R.im[b] });
    const bx = b % n, by = Math.floor(b / n), kx = bx <= n / 2 ? bx : bx - n, ky = by <= n / 2 ? by : by - n;
    const wx = (2 * Math.PI * kx) / n, wy = (2 * Math.PI * ky) / n, wn = Math.hypot(wx, wy);
    // position defect along the dominant wave vector: phase = −ω·Δ  →  Δ = −phase/|ω|
    return { rel: Math.sqrt(err / nrm), energy: eS / eR, amp: N.C.abs(ratio), phase: N.C.arg(ratio), pos: -N.C.arg(ratio) / wn, wx, wy };
  }
  function theory(m, wx, wy, t) {
    const o = OPS[m];
    if (!o.op || (o.lim && P.limiter) || o.op.scheme === 'maccormack' || P.noise > 0) return null;
    const fx = P.vx - Math.floor(P.vx), fy = P.vy - Math.floor(P.vy);
    let H = N.C.mul(N.response(o.op.kernel, fx, wx), N.response(o.op.kernel, fy, wy));
    if (o.op.scheme === 'bfecc') H = N.bfeccResponse(H);
    return P.a >= 1 ? N.C.pow(H, t) : N.recursiveResponse(P.a, H, t);
  }
  function render() {
    const n = st.n;
    gray(st.cRef, st.ref, n);
    const rows = [];
    P.methods.forEach((m, j) => {
      gray(st.cM[j], st.s[m], n);
      const k = metrics(st.s[m]);
      if (st.t > 0 && st.hist[m].err.at(-1)[0] !== st.t) { st.hist[m].err.push([st.t, k.rel]); st.hist[m].en.push([st.t, k.energy]); }
      const th = theory(m, k.wx, k.wy, st.t);
      st.cM[j].parentElement.querySelector('[data-sub]').textContent = `error ${(100 * k.rel).toFixed(1)}% · energy ${(100 * k.energy).toFixed(0)}%`;
      rows.push(`<tr><td class="l">${OPS[m].label}</td><td>${fmt(100 * k.rel, 1)}%</td><td>${fmt(100 * k.energy, 1)}%</td>
        <td>${fmt(k.amp, 4)}${th ? ` <span class="muted">(theory ${fmt(N.C.abs(th), 4)})</span>` : ''}</td>
        <td>${fmt(k.phase, 4)}${th ? ` <span class="muted">(${fmt(N.C.arg(th), 4)})</span>` : ''}</td><td>${fmt(k.pos, 3)} px</td></tr>`);
    });
    const d = new Float64Array(n * n), s0 = st.s[P.methods[0]];
    for (let i = 0; i < d.length; i++) d[i] = s0[i] - st.ref[i];
    diverging(st.cErr, d, n, 100);
    spectrum(st.cSpec, s0, n);
    const k0 = metrics(st.f0);
    reads.innerHTML = `<div class="table-wrap"><table class="data"><thead><tr><th class="l" scope="col">After ${st.t} step${st.t === 1 ? '' : 's'}</th>
      <th scope="col">rel. L2 error ↓</th><th scope="col">texture energy</th><th scope="col">amplitude at ω* <span class="dir">(1 = exact)</span></th>
      <th scope="col">phase at ω* (rad)</th><th scope="col">position defect</th></tr></thead><tbody>${rows.join('')}</tbody>
      <caption>ω* = dominant frequency of the texture, (${fmt(k0.wx / Math.PI, 3)}π, ${fmt(k0.wy / Math.PI, 3)}π). Theory: Ĥᵗ for pure transport, Proposition 2's finite-t response for a &lt; 1; not available for nonlinear (limited) schemes, MacCormack or with random texture. Energy: all non-DC energy relative to the exact translation.</caption></table></div>`;
    bar.querySelector('[data-t]').textContent = `step ${st.t} / ${P.maxSteps}`;
    drawCharts();
  }
  function drawCharts() {
    charts.innerHTML = '';
    const mk = (title, key, ylab, ydom) => {
      const box = document.createElement('div'); charts.appendChild(box);
      box.innerHTML = `<p class="chart-title">${title}</p>`;
      const all = P.methods.flatMap((m) => st.hist[m][key].map((p) => p[1]));
      const ymax = ydom ?? Math.max(0.05, ...all) * 1.08;
      const c = chart(box, { width: 420, height: 220, x: { domain: [0, P.maxSteps], label: 'step t' }, y: { domain: [0, ymax], label: ylab, format: key === 'en' || key === 'err' ? (v) => `${Math.round(v * 100)}%` : undefined }, margin: { left: 64 } });
      P.methods.forEach((m) => c.line(st.hist[m][key], { key: OPS[m].style }));
      if (key === 'en') c.hline(1);
      c.hover(P.methods.map((m) => ({ key: OPS[m].style, label: OPS[m].label, at: (xv) => { const h = st.hist[m][key]; const i = Math.round(xv); const p = h.find((q) => q[0] === i); return p ? p[1] : NaN; } })),
        { title: (v) => `step ${Math.round(v)}`, format: (v) => `${(100 * v).toFixed(1)}%`, snap: Math.round });
      legend(box, P.methods.map((m) => ({ key: OPS[m].style, label: OPS[m].label })));
    };
    mk('Error accumulation', 'err', 'relative L2 error');
    const enMax = Math.max(1.1, ...P.methods.flatMap((m) => st.hist[m].en.map((p) => p[1]))) * 1.05;
    mk('Texture energy kept', 'en', 'energy vs exact', enMax);
    note.innerHTML = P.a < 1
      ? `With a = ${P.a.toFixed(2)} the output mixes fresh input and transported history (Eq. 1); dissipation now saturates at the steady state of Proposition 2.`
      : 'Pure transport: every step re-interpolates the previous output, so the per-step response compounds as Ĥᵗ.';
  }
  function loop() {
    clearTimeout(timer);
    if (!playing) return;
    if (!stepOnce()) { setPlaying(false); return; }
    render();
    timer = setTimeout(loop, 40);
  }
  function setPlaying(v) { playing = v; const b = bar.querySelector('[data-a=play]'); b.textContent = v ? 'Pause' : 'Play'; b.setAttribute('aria-pressed', String(v)); loop(); }
  bar.addEventListener('click', (e) => {
    const a = e.target.closest('[data-a]')?.dataset.a;
    if (a === 'play') { if (st.t >= P.maxSteps) reset(); setPlaying(!playing); }
    if (a === 'step') { setPlaying(false); if (stepOnce()) render(); }
    if (a === 'reset') { setPlaying(false); reset(); }
  });
  window.addEventListener('themechange', () => render());
  new IntersectionObserver(([en]) => { if (!en.isIntersecting && playing) setPlaying(false); }).observe(root);
  reset();
  if (!reducedMotion()) setPlaying(true);
}
