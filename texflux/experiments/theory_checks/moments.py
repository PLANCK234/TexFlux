"""E7b: why do cubic and Lanczos transports not converge (E7)? Kernel moments vs implementation, and a moment correction.

For a shift d (sampling f at n - d with taps k = offsets), consistency of a transport needs the moment conditions
    M0 = sum_k w_k = 1,      M1 = sum_k k w_k = d.
A first-moment defect e(d) = M1 - d moves the content by d + e(d) per step; at fixed CFL and fixed physical duration the number of
steps is K ~ 1/h, so the accumulated position error K e(d) h = (T/c) e(d) is independent of h: zero order of accuracy.

Kernels (float64 references, periodic convolution, no table quantisation):
  keys(-0.75)  OpenCV's cubic;  keys(-0.5)  Catmull-Rom (first moment exact);  lanczos4  OpenCV's normalised Lanczos-4 window;
  *_mc         the same weights after the minimal moment correction w_k + alpha + beta k that restores M0 = 1 and M1 = d.
OpenCV's cv2.remap versions are run on the same 1-row problems (shifts on its 1/32 grid) to separate the kernel from the library.
Convergence: f(x) = sin(2 pi x) + 0.5 sin(4 pi x + 1) on [0,1), N in {32..1024}, CFL c = 3/8 px/step and an off-grid c = 0.3,
K = N * 3/16 / c steps (fixed physical displacement 3/16). Also reported: max_d |e(d)| and max_omega |H_rel| (amplification).
usage: moments.py OUT_JSON"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np


def keys_w(A, d):
    def k(x):
        x = abs(x)
        if x <= 1:
            return (A + 2) * x ** 3 - (A + 3) * x ** 2 + 1
        if x < 2:
            return A * x ** 3 - 5 * A * x ** 2 + 8 * A * x - 4 * A
        return 0.0
    ks = np.array([-1, 0, 1, 2]); return ks, np.array([k(kk - d) for kk in ks])


def lanczos4_w(d):
    ks = np.arange(-3, 5); xs = ks - d
    w = np.where(np.abs(xs) < 1e-12, 1.0, 4 * np.sin(np.pi * xs) * np.sin(np.pi * xs / 4) / (np.pi ** 2 * xs ** 2 + 1e-300))
    return ks, w / w.sum()  # OpenCV normalises the Lanczos-4 weights to sum 1


def moment_correct(ks, w, d):
    """minimal correction w + alpha + beta*k (least squares in the weights) with sum w = 1 and sum k w = d"""
    S0, S1, S2 = len(ks), ks.sum(), (ks ** 2).sum()
    r0, r1 = 1 - w.sum(), d - (ks * w).sum()
    det = S0 * S2 - S1 ** 2
    alpha = (r0 * S2 - r1 * S1) / det; beta = (r1 * S0 - r0 * S1) / det
    return ks, w + alpha + beta * ks


KERNELS = {'keys(-0.75)': lambda d: keys_w(-0.75, d), 'keys(-0.5)': lambda d: keys_w(-0.5, d), 'lanczos4': lanczos4_w,
           'keys(-0.75)_mc': lambda d: moment_correct(*keys_w(-0.75, d), d), 'lanczos4_mc': lambda d: moment_correct(*lanczos4_w(d), d),
           'bilinear': lambda d: (np.array([0, 1]), np.array([1 - d, d]))}


def shift_periodic(f, ks, w):  # g[n] = sum_k w_k f[n - k]
    return sum(wk * np.roll(f, kk) for kk, wk in zip(ks, w))


def u0(x):
    return np.sin(2 * np.pi * x) + 0.5 * np.sin(4 * np.pi * x + 1)


def run(N, c, kern):
    x = np.arange(N) / N; f = u0(x)
    n_int, d = int(np.floor(c)), c - np.floor(c)
    ks, w = kern(d)
    K = int(round(N * (3 / 16) / c))
    for _ in range(K):
        f = shift_periodic(f, ks + n_int, w)
    return float(np.sqrt(np.mean((f - u0(x - K * c / N)) ** 2)))


def run_cv(N, c, interp):
    x = np.arange(N) / N; f = np.tile(u0(x).astype(np.float32), (4, 1))
    K = int(round(N * (3 / 16) / c))
    mx = (np.arange(N, dtype=np.float32) - c)[None].repeat(4, 0); my = np.repeat(np.arange(4, dtype=np.float32)[:, None], N, 1)
    for _ in range(K):
        f = cv2.remap(f, mx, my, interp, borderMode=cv2.BORDER_WRAP)
    return float(np.sqrt(np.mean((f[2].astype(np.float64) - u0(x - K * c / N)) ** 2)))


def main():
    Ns = (32, 64, 128, 256, 512, 1024)
    out = {'N': Ns, 'moments': {}, 'max_gain': {}, 'conv': {}}
    dgrid = np.linspace(0, 1, 129)[:-1]
    w_ = np.linspace(0, np.pi, 257)
    for name, kern in KERNELS.items():
        e = [abs((kern(d)[0] * kern(d)[1]).sum() - d) for d in dgrid]
        s0 = [abs(kern(d)[1].sum() - 1) for d in dgrid]
        out['moments'][name] = {'max_first_moment_defect': float(max(e)), 'max_zeroth_moment_defect': float(max(s0))}
        g = 0.0
        for d in dgrid:
            ks, w = kern(d)
            H = (w[None] * np.exp(-1j * np.outer(w_, ks))).sum(1) * np.exp(1j * w_ * d)
            g = max(g, float(np.abs(H).max()))
        out['max_gain'][name] = g
    for c in (3 / 8, 0.3):
        for name, kern in KERNELS.items():
            errs = [run(N, c, kern) for N in Ns]
            out['conv'][f'{name}@c={c:.3f}'] = {'errors': errs, 'orders': [float(np.log2(errs[i] / errs[i + 1])) for i in range(len(errs) - 1)]}
    for name, it in (('opencv_cubic', cv2.INTER_CUBIC), ('opencv_lanczos4', cv2.INTER_LANCZOS4), ('opencv_linear', cv2.INTER_LINEAR)):
        errs = [run_cv(N, 3 / 8, it) for N in Ns]
        out['conv'][f'{name}@c=0.375'] = {'errors': errs, 'orders': [float(np.log2(errs[i] / errs[i + 1])) for i in range(len(errs) - 1)]}
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
    for k, v in out['moments'].items():
        print(f'{k:16s} max|M1-d| {v["max_first_moment_defect"]:.2e}  max|M0-1| {v["max_zeroth_moment_defect"]:.1e}  max|H| {out["max_gain"][k]:.4f}')
    for k, v in out['conv'].items():
        print(f'{k:24s}', ' '.join(f'{e:.1e}' for e in v['errors']), ' orders', ' '.join(f'{o:.2f}' for o in v['orders']))


if __name__ == '__main__':
    main()
