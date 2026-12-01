// TexFlux numerical core: interpolation kernels, frequency responses, transports, recursion and the closed forms of the
// paper. Pure functions, no DOM. Conventions follow texflux/experiments/theory_checks/moments.py and synth.py:
// shifting content by c pixels per step samples f at n - c; with c = n0 + d (0 <= d < 1) the output is
//   g[n] = sum_k w_k(d) f[n - n0 - k]
// and the response relative to the exact shift is  Ĥ(ω) = e^{iωd} Σ_k w_k(d) e^{-iωk}.
// Regression-tested against the paper's float64 reference results in tests/numerics.test.mjs.

// ------------------------------------------------------------------ complex helpers
export const C = {
  mul: (a, b) => ({ re: a.re * b.re - a.im * b.im, im: a.re * b.im + a.im * b.re }),
  div: (a, b) => { const d = b.re * b.re + b.im * b.im; return { re: (a.re * b.re + a.im * b.im) / d, im: (a.im * b.re - a.re * b.im) / d }; },
  abs: (a) => Math.hypot(a.re, a.im),
  arg: (a) => Math.atan2(a.im, a.re),
  scale: (a, s) => ({ re: a.re * s, im: a.im * s }),
  pow: (a, n) => { const r = Math.pow(Math.hypot(a.re, a.im), n), t = Math.atan2(a.im, a.re) * n; return { re: r * Math.cos(t), im: r * Math.sin(t) }; },
};

// ------------------------------------------------------------------ kernels
function keys(A, d) {
  const k = (x) => {
    x = Math.abs(x);
    if (x <= 1) return (A + 2) * x ** 3 - (A + 3) * x ** 2 + 1;
    if (x < 2) return A * x ** 3 - 5 * A * x ** 2 + 8 * A * x - 4 * A;
    return 0;
  };
  const ks = [-1, 0, 1, 2];
  return { ks, w: ks.map((kk) => k(kk - d)) };
}

function lanczos4(d) {
  const ks = [-3, -2, -1, 0, 1, 2, 3, 4];
  const w = ks.map((kk) => {
    const x = kk - d;
    return Math.abs(x) < 1e-12 ? 1 : (4 * Math.sin(Math.PI * x) * Math.sin(Math.PI * x / 4)) / (Math.PI ** 2 * x * x);
  });
  const s = w.reduce((p, q) => p + q, 0);
  return { ks, w: w.map((v) => v / s) }; // OpenCV normalises the Lanczos-4 weights to sum 1
}

/** Minimal correction w + c0 + c1·k restoring M0 = 1 and M1 = d (Proposition 1, item 3; moments.py moment_correct). */
export function momentCorrect({ ks, w }, d) {
  const S0 = ks.length, S1 = ks.reduce((p, k) => p + k, 0), S2 = ks.reduce((p, k) => p + k * k, 0);
  const r0 = 1 - w.reduce((p, q) => p + q, 0), r1 = d - ks.reduce((p, k, i) => p + k * w[i], 0);
  const det = S0 * S2 - S1 * S1;
  const alpha = (r0 * S2 - r1 * S1) / det, beta = (r1 * S0 - r0 * S1) / det;
  return { ks, w: w.map((v, i) => v + alpha + beta * ks[i]) };
}

export const KERNELS = {
  nearest: { label: 'Nearest', short: 'NN', weights: (d) => (d < 0.5 ? { ks: [0], w: [1] } : { ks: [1], w: [1] }), symmetric: false },
  bilinear: { label: 'Bilinear', short: 'L', weights: (d) => ({ ks: [0, 1], w: [1 - d, d] }), symmetric: true },
  cubic: { label: 'OpenCV cubic (Keys A = −0.75)', short: 'C', weights: (d) => keys(-0.75, d), symmetric: true },
  catmull: { label: 'Catmull–Rom (Keys A = −0.5)', short: 'CR', weights: (d) => keys(-0.5, d), symmetric: true },
  lanczos: { label: 'Lanczos-4 (normalised)', short: 'LZ', weights: lanczos4, symmetric: true },
  cubic_mc: { label: 'Moment-corrected cubic', short: 'Cmc', weights: (d) => momentCorrect(keys(-0.75, d), d), symmetric: true },
  lanczos_mc: { label: 'Moment-corrected Lanczos-4', short: 'LZmc', weights: (d) => momentCorrect(lanczos4(d), d), symmetric: true },
};

/** weights for an arbitrary real displacement c: integer part n0 and fractional taps */
export function taps(kernel, c) {
  const n0 = Math.floor(c), d = c - n0;
  const { ks, w } = KERNELS[kernel].weights(d);
  return { n0, d, ks, w };
}

export function moments(kernel, d) {
  const { ks, w } = KERNELS[kernel].weights(d);
  return { M0: w.reduce((p, q) => p + q, 0), M1: ks.reduce((p, k, i) => p + k * w[i], 0) };
}

/** Keys first-moment defect, closed form of Eq. (5): M1 − δ = −(2A+1) δ(1−δ)(1−2δ). */
export const keysDefect = (A, d) => -(2 * A + 1) * d * (1 - d) * (1 - 2 * d);

/** Relative response Ĥ(ω) = H_δ(ω) e^{iωδ} of the plain interpolator. */
export function response(kernel, d, omega) {
  const { ks, w } = KERNELS[kernel].weights(d);
  let re = 0, im = 0;
  for (let i = 0; i < ks.length; i++) { re += w[i] * Math.cos(omega * ks[i]); im -= w[i] * Math.sin(omega * ks[i]); }
  const c = Math.cos(omega * d), s = Math.sin(omega * d);
  return { re: re * c - im * s, im: re * s + im * c };
}

/** BFECC response under uniform translation (Proposition B.1): B̂ = Ĥ (3 − |Ĥ|²)/2 (symmetric kernel). */
export function bfeccResponse(H) {
  const f = (3 - (H.re * H.re + H.im * H.im)) / 2;
  return { re: H.re * f, im: H.im * f };
}
export const bfeccAmp = (r) => (r * (3 - r * r)) / 2;

/** Relative response of a scheme ('plain' | 'bfecc') with a kernel. */
export function schemeResponse(kernel, scheme, d, omega) {
  const H = response(kernel, d, omega);
  return scheme === 'bfecc' ? bfeccResponse(H) : H;
}

/** Proposition 2: response after t recursion steps, (1−a) Σ_{k<t} x^k + x^t with x = aĤ, and the steady state R. */
export function recursiveResponse(a, H, t) {
  const x = C.scale(H, a);
  let acc = { re: 0, im: 0 }, p = { re: 1, im: 0 };
  for (let k = 0; k < t; k++) { acc = { re: acc.re + p.re, im: acc.im + p.im }; p = C.mul(p, x); }
  return { re: (1 - a) * acc.re + p.re, im: (1 - a) * acc.im + p.im };
}
export function steadyR(a, H) {
  return C.div({ re: 1 - a, im: 0 }, { re: 1 - a * H.re, im: -a * H.im });
}
/** |R|² = (1−a)² / (1 − 2aq cos φ + a²q²)  (Eq. 9) */
export const steadyR2 = (a, q, phi) => (1 - a) ** 2 / (1 - 2 * a * q * Math.cos(phi) + a * a * q * q);

// ------------------------------------------------------------------ 1-D periodic transport (Float64Array)
const mod = (i, n) => ((i % n) + n) % n;

export function shift1d(f, kernel, c, out = new Float64Array(f.length)) {
  const n = f.length, { n0, ks, w } = taps(kernel, c);
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let j = 0; j < ks.length; j++) s += w[j] * f[mod(i - n0 - ks[j], n)];
    out[i] = s;
  }
  return out;
}

// ------------------------------------------------------------------ 2-D periodic transport (separable kernels)
/** f: Float64Array of size h*w (row-major); shift content by (cx, cy). */
export function shift2d(f, w, h, kernel, cx, cy) {
  const tx = taps(kernel, cx), ty = taps(kernel, cy);
  const tmp = new Float64Array(w * h), out = new Float64Array(w * h);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let j = 0; j < tx.ks.length; j++) s += tx.w[j] * f[row + mod(x - tx.n0 - tx.ks[j], w)];
      tmp[row + x] = s;
    }
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let j = 0; j < ty.ks.length; j++) s += ty.w[j] * tmp[mod(y - ty.n0 - ty.ks[j], h) * w + x];
      out[y * w + x] = s;
    }
  }
  return out;
}

/** min–max limiter bounds: 3×3 erode/dilate of s (periodic, as transports_more._morph under BORDER_WRAP), sampled with
 *  nearest-neighbour at the departure point. */
function limiterBounds(s, w, h, cx, cy) {
  const lo0 = new Float64Array(w * h), hi0 = new Float64Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let lo = Infinity, hi = -Infinity;
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      const v = s[mod(y + dy, h) * w + mod(x + dx, w)]; if (v < lo) lo = v; if (v > hi) hi = v;
    }
    lo0[y * w + x] = lo; hi0[y * w + x] = hi;
  }
  return [shift2d(lo0, w, h, 'nearest', cx, cy), shift2d(hi0, w, h, 'nearest', cx, cy)];
}

/** One transport step of a scheme on a periodic 2-D field.
 *  scheme: 'plain' | 'bfecc' | 'maccormack'; limiter: boolean (ignored for plain unless plainLimited). */
export function transport2d(s, w, h, { kernel = 'bilinear', scheme = 'plain', limiter = false }, cx, cy) {
  if (scheme === 'plain') {
    const out = shift2d(s, w, h, kernel, cx, cy);
    return limiter ? clampTo(out, ...limiterBounds(s, w, h, cx, cy)) : out;
  }
  const fwd = shift2d(s, w, h, kernel, cx, cy);
  const back = shift2d(fwd, w, h, kernel, -cx, -cy);
  let out;
  if (scheme === 'bfecc') {
    const corr = new Float64Array(w * h);
    for (let i = 0; i < corr.length; i++) corr[i] = s[i] + 0.5 * (s[i] - back[i]);
    out = shift2d(corr, w, h, kernel, cx, cy);
  } else if (scheme === 'maccormack') {
    out = new Float64Array(w * h);
    for (let i = 0; i < out.length; i++) out[i] = fwd[i] + 0.5 * (s[i] - back[i]);
  } else throw new Error(scheme);
  return limiter ? clampTo(out, ...limiterBounds(s, w, h, cx, cy)) : out;
}
function clampTo(out, lo, hi) {
  for (let i = 0; i < out.length; i++) out[i] = Math.min(Math.max(out[i], lo[i]), hi[i]);
  return out;
}

// ------------------------------------------------------------------ FFT (radix-2, in place) and exact Fourier shift
export function fft(re, im, inverse = false) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (2 * Math.PI) / len * (inverse ? 1 : -1), wr = Math.cos(ang), wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const ar = re[i + k + len / 2] * cr - im[i + k + len / 2] * ci, ai = re[i + k + len / 2] * ci + im[i + k + len / 2] * cr;
        re[i + k + len / 2] = re[i + k] - ar; im[i + k + len / 2] = im[i + k] - ai;
        re[i + k] += ar; im[i + k] += ai;
        const t = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = t;
      }
    }
  }
  if (inverse) for (let i = 0; i < n; i++) { re[i] /= n; im[i] /= n; }
}

export function fft2(f, w, h) {
  const re = Float64Array.from(f), im = new Float64Array(w * h);
  const rr = new Float64Array(w), ri = new Float64Array(w);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) { rr[x] = re[y * w + x]; ri[x] = im[y * w + x]; }
    fft(rr, ri); for (let x = 0; x < w; x++) { re[y * w + x] = rr[x]; im[y * w + x] = ri[x]; }
  }
  const cr = new Float64Array(h), ci = new Float64Array(h);
  for (let x = 0; x < w; x++) {
    for (let y = 0; y < h; y++) { cr[y] = re[y * w + x]; ci[y] = im[y * w + x]; }
    fft(cr, ci); for (let y = 0; y < h; y++) { re[y * w + x] = cr[y]; im[y * w + x] = ci[y]; }
  }
  return { re, im };
}

/** Exact periodic translation by (dx, dy) via the DFT (synth.py shift_exact). Nyquist bins are kept real-symmetric. */
export function shiftExact2d(f, w, h, dx, dy) {
  const { re, im } = fft2(f, w, h);
  for (let y = 0; y < h; y++) {
    const fy = y <= h / 2 ? y / h : y / h - 1;
    for (let x = 0; x < w; x++) {
      const fx = x <= w / 2 ? x / w : x / w - 1;
      // Nyquist bins: taking the real part of the inverse (as numpy does in synth.py) makes the sign of ±0.5 irrelevant
      const ph = -2 * Math.PI * (fx * dx + fy * dy);
      const i = y * w + x, c = Math.cos(ph), s = Math.sin(ph), r = re[i], m = im[i];
      re[i] = r * c - m * s; im[i] = r * s + m * c;
    }
  }
  // inverse 2-D
  const rr = new Float64Array(w), ri = new Float64Array(w), out = new Float64Array(w * h);
  const cr = new Float64Array(h), ci = new Float64Array(h);
  for (let x = 0; x < w; x++) {
    for (let y = 0; y < h; y++) { cr[y] = re[y * w + x]; ci[y] = im[y * w + x]; }
    fft(cr, ci, true); for (let y = 0; y < h; y++) { re[y * w + x] = cr[y]; im[y * w + x] = ci[y]; }
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) { rr[x] = re[y * w + x]; ri[x] = im[y * w + x]; }
    fft(rr, ri, true); for (let x = 0; x < w; x++) out[y * w + x] = rr[x];
  }
  return out;
}

// ------------------------------------------------------------------ deterministic random numbers
export function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
export function gaussian(rand) {
  let u = 0; while (u === 0) u = rand();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rand());
}

// ------------------------------------------------------------------ temporal statistics (Proposition 3, Eq. 18)
/** Autocovariance C(d)/C(0) of a stationary AR(2) n_t = φ1 n_{t−1} + φ2 n_{t−2} + ε_t (Yule–Walker). AR(1): φ2 = 0. */
export function ar2Acf(phi1, phi2, L) {
  const r = new Float64Array(L + 1);
  r[0] = 1; r[1] = phi1 / (1 - phi2);
  for (let d = 2; d <= L; d++) r[d] = phi1 * r[d - 1] + phi2 * r[d - 2];
  return r;
}
export const ar2Stationary = (phi1, phi2) => Math.abs(phi2) < 1 && phi1 + phi2 < 1 && phi2 - phi1 < 1;

/** Eq. (13) for real x = aĤ (real transport amplitude h): E|ν|²/C(0) = (1−a)²/(1−x²) [1 + 2 Σ_{d≥1} r(d) x^d]. */
export function keptIncoherent(a, h, acf) {
  const x = a * h;
  let s = 1, p = 1;
  for (let d = 1; d < acf.length; d++) { p *= x; s += 2 * acf[d] * p; }
  return ((1 - a) ** 2 / (1 - x * x)) * s;
}
/** Eq. (14): AR(1), exact transport. */
export const ar1Kept = (a, rho) => ((1 - a) / (1 + a)) * ((1 + a * rho) / (1 - a * rho));
/** Eq. (15): flicker ratio, AR(1), exact transport. */
export const ar1Flicker = (a, rho) => (1 - a) ** 2 / ((1 + a) * (1 - a * rho));

/** Eq. (18) with real x: E_temp/C(0) = 2V − 2(xV + (1−a)² Σ_{j≥0} x^j r(j+1)), V normalised. */
export function tempError(a, h, acf) {
  const x = a * h, V = keptIncoherent(a, h, acf);
  let s = 0, p = 1;
  for (let j = 0; j + 1 < acf.length; j++) { s += p * acf[j + 1]; p *= x; }
  return 2 * V - 2 * (x * V + (1 - a) ** 2 * s);
}

// ------------------------------------------------------------------ Proposition 4 (local benefit criterion; the paper writes beta = gamma - 1)
/** benefitF of formal/TexFlux/Benefit.lean: ground-truth error at weight a minus the error without propagation.
 *  Coherent part uses R = (1−a)/(1−ah); the random part uses the exact-transport AR(1) law (Eq. 17), as in the Lean model. */
export function benefitF(h, beta, G, P, s2, rho, a) {
  const R = (1 - a) / (1 - a * h);
  return ((R - 1 + R * beta) * G) ** 2 + (R * P) ** 2 + s2 * ar1Kept(a, rho) - (beta * beta * G * G + P * P + s2);
}
export const groundTruthError = (h, beta, G, P, s2, rho, a) => benefitF(h, beta, G, P, s2, rho, a) + beta * beta * G * G + P * P + s2;
/** Λ of Eq. (20). benefitF'(0) = −2Λ (theorem benefitF_deriv). */
export const Lambda = (h, beta, G, P, s2, rho) => (1 - h) * (beta * (1 + beta) * G * G + P * P) + (1 - rho) * s2;

/** argmin over a ∈ [0, amax] of the closed form, by dense 1-D search (the paper: "one-dimensional search"). */
export function optimalWeight(h, beta, G, P, s2, rho, amax = 0.99, n = 991) {
  let best = 0, bestE = Infinity;
  for (let i = 0; i < n; i++) {
    const a = (amax * i) / (n - 1), e = groundTruthError(h, beta, G, P, s2, rho, a);
    if (e < bestE - 1e-15) { bestE = e; best = a; }
  }
  return { a: best, error: bestE };
}

// ------------------------------------------------------------------ OGWM effective weights (Proposition B.2)
export const lamC = (r) => Math.min(1, Math.max(0, 4 * r - 1.5));
export const lamT = (r) => Math.min(1, 4 * r);

// ------------------------------------------------------------------ small dense linear algebra (Theorem 1 demo)
/** Symmetric eigen-decomposition by cyclic Jacobi. A: array of rows (n×n). Returns {values, vectors (columns)}. */
export function jacobiEigen(A, maxSweeps = 100) {
  const n = A.length, a = A.map((r) => Float64Array.from(r)), v = Array.from({ length: n }, (_, i) => {
    const r = new Float64Array(n); r[i] = 1; return r;
  });
  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += a[p][q] * a[p][q];
    if (off < 1e-26) break;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
      if (Math.abs(a[p][q]) < 1e-300) continue;
      const theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
      const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
      const c = 1 / Math.sqrt(t * t + 1), s = t * c;
      for (let k = 0; k < n; k++) {
        const akp = a[k][p], akq = a[k][q]; a[k][p] = c * akp - s * akq; a[k][q] = s * akp + c * akq;
      }
      for (let k = 0; k < n; k++) {
        const apk = a[p][k], aqk = a[q][k]; a[p][k] = c * apk - s * aqk; a[q][k] = s * apk + c * aqk;
      }
      for (let k = 0; k < n; k++) {
        const vkp = v[k][p], vkq = v[k][q]; v[k][p] = c * vkp - s * vkq; v[k][q] = s * vkp + c * vkq;
      }
    }
  }
  const values = a.map((r, i) => r[i]);
  const order = values.map((_, i) => i).sort((i, j) => values[i] - values[j]);
  return { values: order.map((i) => values[i]), vectors: order.map((i) => v.map((r) => r[i])) };
}

/** Degradation of frame t: periodic Gaussian blur (σ px) of a length-n signal, then sampling every s-th pixel starting at
 *  the sub-pixel offset o_t (implemented as an exact Fourier shift by −o_t before sampling). Returns the matrix rows. */
export function degradationMatrix(n, s, sigma, offsets) {
  const rows = [];
  for (const o of offsets) {
    // frequency response of blur followed by shift by -o
    for (let m = 0; m < n / s; m++) {
      const pos = m * s + o; // sample position
      const row = new Float64Array(n);
      for (let j = 0; j < n; j++) {
        // row[j] = sum_k (1/n) B(k) e^{2πi k (pos − j)/n}  (real, symmetric spectrum)
        let acc = 0;
        for (let k = -Math.floor((n - 1) / 2); k <= Math.floor(n / 2); k++) {
          const fk = k / n, B = Math.exp(-2 * Math.PI * Math.PI * sigma * sigma * fk * fk);
          const wgt = (2 * k === n) ? Math.cos(Math.PI * (pos - j)) : Math.cos(2 * Math.PI * fk * (pos - j));
          acc += B * wgt;
        }
        row[j] = acc / n;
      }
      rows.push(row);
    }
  }
  return rows;
}

export function matVec(M, x) { return M.map((r) => r.reduce((p, v, j) => p + v * x[j], 0)); }
export function gram(M) {
  const n = M[0].length, G = Array.from({ length: n }, () => new Float64Array(n));
  for (const r of M) for (let i = 0; i < n; i++) { if (r[i] === 0) continue; for (let j = 0; j < n; j++) G[i][j] += r[i] * r[j]; }
  return G;
}
