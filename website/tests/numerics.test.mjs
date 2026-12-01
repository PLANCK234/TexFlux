// Numerical regression tests: the browser engine (src/js/numerics.js) against the paper's reference results
// (texflux/results/*, extracted to public/data) and against closed forms proved in formal/.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import * as N from '../src/js/numerics.js';

const data = (f) => JSON.parse(readFileSync(new URL(`../public/data/${f}`, import.meta.url), 'utf8'));
const close = (a, b, tol, msg) => assert.ok(Math.abs(a - b) <= tol * Math.max(1, Math.abs(b)), `${msg}: ${a} vs ${b}`);

test('E7b: maximal first-moment defects and gains match moments.py (float64)', () => {
  const m = data('convergence.json').e7b;
  const names = { cubic: 'keys(-0.75)', catmull: 'keys(-0.5)', lanczos: 'lanczos4', cubic_mc: 'keys(-0.75)_mc', lanczos_mc: 'lanczos4_mc', bilinear: 'bilinear' };
  const dgrid = Array.from({ length: 128 }, (_, i) => i / 128);
  for (const [k, ref] of Object.entries(names)) {
    const e = Math.max(...dgrid.map((d) => Math.abs(N.moments(k, d).M1 - d)));
    close(e, m.moments[ref].max_first_moment_defect, 1e-9, `defect ${k}`);
    let g = 0;
    for (const d of dgrid) for (let i = 0; i <= 256; i++) g = Math.max(g, N.C.abs(N.response(k, d, (Math.PI * i) / 256)));
    close(g, m.max_gain[ref], 1e-9, `gain ${k}`);
  }
});

test('E7b: 1-D convergence errors at CFL 0.375 reproduce moments.py exactly', () => {
  const m = data('convergence.json').e7b;
  const names = { cubic: 'keys(-0.75)', catmull: 'keys(-0.5)', lanczos: 'lanczos4', cubic_mc: 'keys(-0.75)_mc', lanczos_mc: 'lanczos4_mc', bilinear: 'bilinear' };
  const u0 = (x) => Math.sin(2 * Math.PI * x) + 0.5 * Math.sin(4 * Math.PI * x + 1);
  const c = 0.375;
  for (const [k, ref] of Object.entries(names)) {
    m.N.forEach((n, idx) => {
      let f = Float64Array.from({ length: n }, (_, i) => u0(i / n));
      const K = Math.round((n * 3) / 16 / c);
      for (let s = 0; s < K; s++) f = N.shift1d(f, k, c);
      let e = 0; for (let i = 0; i < n; i++) e += (f[i] - u0(i / n - (K * c) / n)) ** 2;
      close(Math.sqrt(e / n), m.conv[`${ref}@c=0.375`].errors[idx], 1e-8, `${k} N=${n}`);
    });
  }
});

test('Proposition 1: Keys first-moment defect closed form; 0.029 px at δ = 0.375', () => {
  for (let i = 1; i < 20; i++) {
    const d = i / 20;
    close(N.moments('cubic', d).M1 - d, N.keysDefect(-0.75, d), 1e-12, `d=${d}`);
    close(N.moments('catmull', d).M1 - d, 0, 1e-12, 'Catmull-Rom exact');
  }
  close(Math.abs(N.keysDefect(-0.75, 0.375)), 0.0293, 5e-4, 'paper value');
});

test('E1: closed-form N-step amplitudes match the values stored with the cv2.remap measurements', () => {
  const e1 = data('e1.json');
  const kern = { lin: 'bilinear', cub: 'cubic', lz: 'lanczos' };
  let n = 0;
  for (const r of e1.rows) {
    const w = (2 * Math.PI) / r.period;
    const H = N.schemeResponse(kern[r.kind], r.scheme, r.d, w);
    close(N.C.abs(H) ** r.N, r.amp_theory, 1e-7, `${r.kind}/${r.scheme} d=${r.d} P=${r.period} N=${r.N}`);
    // and the browser closed form agrees with the cv2 measurement to the paper's reported accuracy
    assert.ok(Math.abs(N.C.abs(H) ** r.N - r.amp) < 1e-4);
    n++;
  }
  assert.ok(n > 300);
});

test('Proposition 3: BFECC amplitude map and phase', () => {
  close(N.bfeccAmp(1), 1, 1e-15, 'f(1)'); close(N.bfeccAmp(2), -1, 1e-15, 'f(2)');
  for (let e = 0.01; e < 0.5; e += 0.07) close(N.bfeccAmp(1 - e), 1 - 1.5 * e * e + 0.5 * e ** 3, 1e-12, 'f(1-e)');
  const H = N.response('bilinear', 0.3, 1.1), B = N.bfeccResponse(H);
  close(N.C.arg(B), N.C.arg(H), 1e-12, 'phase kept');
});

test('Proposition 2: finite-t response converges to R; |R|² closed form', () => {
  const H = N.response('cubic', 0.4, 1.3), a = 0.7;
  const R = N.steadyR(a, H), Rt = N.recursiveResponse(a, H, 400);
  close(Rt.re, R.re, 1e-10, 're'); close(Rt.im, R.im, 1e-10, 'im');
  close(N.C.abs(R) ** 2, N.steadyR2(a, N.C.abs(H), N.C.arg(H)), 1e-12, '|R|^2');
});

test('2-D engine: linear transports of a sinusoid follow |Ĥ|^N (no limiter)', () => {
  const w = 64, h = 64, period = 8, steps = 6, cx = 0.3;
  let f = Float64Array.from({ length: w * h }, (_, i) => Math.cos((2 * Math.PI * (i % w)) / period));
  for (const [kernel, scheme] of [['bilinear', 'plain'], ['bilinear', 'bfecc'], ['lanczos', 'plain']]) {
    let s = f;
    for (let t = 0; t < steps; t++) s = N.transport2d(s, w, h, { kernel, scheme }, cx, 0);
    const amp = Math.sqrt((2 * s.reduce((p, v) => p + v * v, 0)) / s.length);
    close(amp, N.C.abs(N.schemeResponse(kernel, scheme, cx, (2 * Math.PI) / period)) ** steps, 1e-9, `${kernel}/${scheme}`);
  }
  const ex = N.shiftExact2d(f, w, h, 2.5, 0);
  for (let i = 0; i < w; i++) close(ex[i], Math.cos((2 * Math.PI * (i - 2.5)) / period), 1e-9, 'exact shift');
});

test('Proposition 3: AR(1) closed forms; 2.85× the i.i.d. value at a = 0.8, ρ = 0.6', () => {
  const acf = N.ar2Acf(0.6, 0, 400);
  close(N.keptIncoherent(0.8, 1, acf), N.ar1Kept(0.8, 0.6), 1e-10, 'series vs closed form');
  close(N.ar1Kept(0.8, 0.6) / N.ar1Kept(0.8, 0), 2.85, 2e-3, 'paper 2.85');
  // Eq. (21) with exact transport, AR(1): temporal error = 2 C(0) × flicker ratio × (1−ρ)
  close(N.tempError(0.6, 1, N.ar2Acf(0.4, 0, 400)), 2 * (1 - 0.4) * N.ar1Flicker(0.6, 0.4), 1e-9, 'E_temp');
});

test('Proposition 4: benefitF matches the Lean model; derivative −2Λ; the a = 2/3 counterexample', () => {
  const r = N.mulberry32(7);
  for (let i = 0; i < 50; i++) {
    const p = [r(), r() * 3 - 1.5, 0.5 + r(), r(), r(), r() * 1.8 - 0.9];
    const eps = 1e-7, d = N.benefitF(...p, eps) / eps;
    close(d, -2 * N.Lambda(...p), 1e-4, 'slope');
    close(N.benefitF(...p, 0), 0, 1e-14, "F(0)");
  }
  // local_is_not_global: g = b = 1 (β = 1, P = 0), h = 1/2, no random texture
  close(N.groundTruthError(0.5, 1, 1, 0, 0, 0, 0), 1, 1e-15, 'E(0)');
  close(N.groundTruthError(0.5, 1, 1, 0, 0, 0, 2 / 3), 0, 1e-15, 'E(2/3)');
  assert.ok(N.groundTruthError(0.5, 1, 1, 0, 0, 0, 0.95) > 0);
  close(N.optimalWeight(0.5, 1, 1, 0, 0, 0).a, 2 / 3, 2e-3, 'argmin');
});

test('Theorem 1: a null-space direction of the stacked degradation is invisible', () => {
  const D = N.degradationMatrix(32, 4, 1.2, [0]);
  const { values, vectors } = N.jacobiEigen(N.gram(D));
  assert.ok(values[0] < 1e-12);
  const Du = N.matVec(D, vectors[0]);
  assert.ok(Math.max(...Du.map(Math.abs)) < 1e-6);
  const D2 = N.degradationMatrix(32, 4, 1.2, [0, 1, 2, 3]);
  assert.ok(N.jacobiEigen(N.gram(D2)).values[0] > values[0]);
});

test('Proposition 4: OGWM centred weight never dissipates more than bilinear; position error ≤ 3/8', () => {
  for (let i = 0; i <= 1000; i++) {
    const r = i / 1000, l = N.lamC(r);
    assert.ok(l * (1 - l) <= r * (1 - r) + 1e-15); assert.ok(Math.abs(l - r) <= 0.375 + 1e-15);
  }
  assert.ok(N.lamT(1 / 8) * (1 - N.lamT(1 / 8)) > (1 / 8) * (7 / 8));
});
