// Hero teaser: a real ground-truth texture patch transported repeatedly by sub-pixel motion with four operators.
// Pure transport (a = 1, no generator, no averaging), periodic grid; reference = exact Fourier shift.
// Live readouts: high-band energy kept, relative L2 error, and measured position drift vs the closed-form
// first-moment prediction t·(M1 − δ) (Proposition 1).
import * as N from './numerics.js';
import { reducedMotion } from './plot.js';

const V = [0.3, 0.15];          // px per step
const T = 64;                    // steps per cycle
const OPS = [
  { key: 'exact', label: 'Exact translation', note: 'Fourier shift (reference)' },
  { key: 'bilinear', label: 'Bilinear', op: { kernel: 'bilinear', scheme: 'plain' }, note: 'dissipates texture' },
  { key: 'bfecc', label: 'BFECC + limiter', op: { kernel: 'bilinear', scheme: 'bfecc', limiter: true }, note: 'keeps more texture' },
  { key: 'cubic', label: 'OpenCV cubic', op: { kernel: 'cubic', scheme: 'plain' }, note: 'amplifies and drifts' },
];

async function loadPatch(src) {
  const img = new Image(); img.src = src; await img.decode();
  const c = document.createElement('canvas'); c.width = img.width; c.height = img.height;
  const g = c.getContext('2d', { willReadFrequently: true }); g.drawImage(img, 0, 0);
  const d = g.getImageData(0, 0, c.width, c.height).data, f = new Float64Array(c.width * c.height);
  for (let i = 0; i < f.length; i++) f[i] = d[4 * i];
  return { f, w: c.width, h: c.height };
}

function draw(ctx, f, w) {
  // show the original (un-mirrored) top-left quadrant; the simulation runs on the full periodic field
  const n = ctx.canvas.width, im = ctx.createImageData(n, n);
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    const v = Math.max(0, Math.min(255, f[y * w + x])), i = 4 * (y * n + x);
    im.data[i] = im.data[i + 1] = im.data[i + 2] = v; im.data[i + 3] = 255;
  }
  ctx.putImageData(im, 0, 0);
}

/** high-band energy (|ω| > π/4 in either axis) and LS shift estimate from low-frequency phases vs a reference */
function analyse(s, ref, w, h) {
  const S = N.fft2(s, w, h), R = N.fft2(ref, w, h);
  let eS = 0, eR = 0, a11 = 0, a12 = 0, a22 = 0, b1 = 0, b2 = 0;
  for (let y = 0; y < h; y++) {
    const ky = y <= h / 2 ? y : y - h;
    for (let x = 0; x < w; x++) {
      const kx = x <= w / 2 ? x : x - w, i = y * w + x;
      const ps = S.re[i] ** 2 + S.im[i] ** 2, pr = R.re[i] ** 2 + R.im[i] ** 2;
      if (Math.abs(kx) > w / 8 || Math.abs(ky) > h / 8) { eS += ps; eR += pr; }
      if ((kx || ky) && Math.abs(kx) <= 6 && Math.abs(ky) <= 6) {
        const cr = S.re[i] * R.re[i] + S.im[i] * R.im[i], ci = S.im[i] * R.re[i] - S.re[i] * R.im[i];
        const wgt = Math.hypot(cr, ci), phi = Math.atan2(ci, cr);       // phi = −2π(kx dx/w + ky dy/h)
        const ux = (-2 * Math.PI * kx) / w, uy = (-2 * Math.PI * ky) / h;
        a11 += wgt * ux * ux; a12 += wgt * ux * uy; a22 += wgt * uy * uy; b1 += wgt * ux * phi; b2 += wgt * uy * phi;
      }
    }
  }
  const det = a11 * a22 - a12 * a12;
  let err = 0, nrm = 0;
  for (let i = 0; i < s.length; i++) { err += (s[i] - ref[i]) ** 2; nrm += (ref[i] - 128) ** 2; }
  return { energy: eS / eR, dx: (a22 * b1 - a12 * b2) / det, dy: (a11 * b2 - a12 * b1) / det, rel: Math.sqrt(err / nrm) };
}

export async function mount(root) {
  const { f, w, h } = await loadPatch(root.dataset.patch);
  const grid = root.querySelector('.teaser-grid');
  const panels = OPS.map((o) => {
    const fig = document.createElement('figure');
    fig.innerHTML = `<canvas width="${w / 2}" height="${h / 2}" aria-label="${o.label}: texture after repeated transport"></canvas>
      <figcaption><b><span class="swatch" style="background:var(--m-${o.key === 'exact' ? 'gt' : o.key})"></span>${o.label}</b>
      <span class="muted">${o.note}</span><br><span class="readout" data-r>—</span></figcaption>`;
    grid.appendChild(fig);
    return { ...o, ctx: fig.querySelector('canvas').getContext('2d'), out: fig.querySelector('[data-r]'), s: f };
  });
  const stepEl = root.querySelector('[data-step]'), playBtn = root.querySelector('[data-play]'), resetBtn = root.querySelector('[data-reset]');
  const eX = N.moments('cubic', V[0]).M1 - V[0], eY = N.moments('cubic', V[1]).M1 - V[1];
  let t = 0, playing = !reducedMotion(), visible = true, timer = null;

  const render = () => {
    const ref = panels[0].s;
    for (const p of panels) {
      draw(p.ctx, p.s, w);
      if (p.key === 'exact') { p.out.textContent = `t = ${t}: reference`; continue; }
      const a = analyse(p.s, ref, w, h);
      let txt = `energy ${(100 * a.energy).toFixed(0)}% · error ${(100 * a.rel).toFixed(1)}%`;
      if (p.key === 'cubic') txt += ` · drift ${Math.hypot(a.dx, a.dy).toFixed(2)} px (pred. ${(t * Math.hypot(eX, eY)).toFixed(2)})`;
      p.out.textContent = txt;
    }
    stepEl.textContent = `step ${String(t).padStart(2, ' ')} / ${T}`;
  };
  const reset = () => { t = 0; for (const p of panels) p.s = f; render(); };
  const step = () => {
    if (t >= T) { reset(); return; }
    t += 1;
    for (const p of panels) {
      p.s = p.key === 'exact' ? N.shiftExact2d(f, w, h, V[0] * t, V[1] * t) : N.transport2d(p.s, w, h, p.op, V[0], V[1]);
    }
    render();
  };
  const loop = () => {
    clearTimeout(timer);
    if (!playing || !visible) return;
    step();
    timer = setTimeout(loop, t === 0 ? 900 : t === T ? 2200 : 110);
  };
  const setPlaying = (v) => { playing = v; playBtn.textContent = v ? 'Pause' : 'Play'; playBtn.setAttribute('aria-pressed', String(v)); loop(); };
  playBtn.addEventListener('click', () => setPlaying(!playing));
  resetBtn.addEventListener('click', () => { reset(); });
  root.querySelector('[data-stepbtn]').addEventListener('click', () => { setPlaying(false); step(); });
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; loop(); }).observe(root);
  render();
  setPlaying(playing);
}
