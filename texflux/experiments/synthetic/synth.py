"""Controlled mechanism experiments for recursive flow-guided propagation (CPU only).

E1  repeated interpolation of a translating sinusoid: measured amplitude/phase vs the closed-form response
    H(w) = sum_k w_k(delta) exp(-i w k) for OpenCV's linear, cubic (Keys A=-0.75) and Lanczos-4 kernels, and the BFECC
    response H (3 - |H|^2) / 2; N-fold and recursive steady state R(w) = (1-a) / (1 - a Hrel(w)).
E2  coherent + incoherent texture under perfect (integer) transport: incoherent energy (1-a)/(1+a), temporal-difference
    energy, and what the energy correction does to both.
E3  long horizon (1000 steps): energy drift, error to the exact translation, overshoot, per scheme.
E4  flow error: exact, smooth random, and biased flow.
E5  scene cut with estimated (DIS) flow and the occlusion check: how long the old scene persists.
usage: synth.py OUT_DIR [--gt PATCH_PNG] [--only E1 E3 ...]
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'eptp'))
import eptp  # noqa: E402

eptp.BORDER = cv2.BORDER_WRAP
TAB = 32  # cv2.remap sub-pixel quantisation


# ---------------------------------------------------------------- kernels and closed-form responses
def weights(kind, d):
    """Tap offsets k and weights w_k for sampling f at position n - d (shift right by d), 0 <= d < 1, as OpenCV does."""
    u = 1 - d  # sample at n - 1 + u: neighbours n-1 (distance u) and n (distance d)
    if kind == 'lin':
        return np.array([0, 1]), np.array([1 - d, d])
    if kind == 'cub':
        A = -0.75

        def k(x):
            x = abs(x)
            return (A + 2) * x ** 3 - (A + 3) * x ** 2 + 1 if x <= 1 else A * x ** 3 - 5 * A * x ** 2 + 8 * A * x - 4 * A
        ks = np.array([-1, 0, 1, 2]); xs = ks - d  # tap at n-k, distance |k - d|
        w = np.array([k(x) for x in xs]); return ks, w / w.sum()
    if kind == 'lz':
        ks = np.arange(-3, 5); xs = ks - d
        w = np.where(np.abs(xs) < 1e-9, 1.0, 4 * np.sin(np.pi * xs) * np.sin(np.pi * xs / 4) / (np.pi ** 2 * xs ** 2 + 1e-30))
        return ks, w / w.sum()
    raise ValueError(kind)


def response(kind, d, w):
    """Frequency response of the interpolation that shifts by d (taps at n-k), relative to the exact shift exp(-i w d)."""
    ks, wk = weights(kind, d)
    H = (wk[None] * np.exp(-1j * np.outer(w, ks))).sum(1)
    return H * np.exp(1j * w * d)


def bfecc_resp(Hrel):
    """Uniform translation: the backward warp has the conjugate response, so BFECC = H (3 - |H|^2) / 2."""
    return Hrel * (3 - np.abs(Hrel) ** 2) / 2


# ---------------------------------------------------------------- helpers
def shift_exact(img, dx, dy):
    """Periodic exact (Fourier) translation by (dx, dy): out(p) = img(p - d)."""
    h, w = img.shape[:2]
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None]
    ph = np.exp(-2j * np.pi * (fx * dx + fy * dy))
    if img.ndim == 3:
        ph = ph[..., None]
    return np.real(np.fft.ifft2(np.fft.fft2(img, axes=(0, 1)) * ph, axes=(0, 1))).astype(np.float32)


def const_flow(h, w, dx, dy):
    """bw (t -> t-1) for content moving by (dx, dy) per frame, and fw (t-1 -> t)."""
    bw = np.empty((h, w, 2), np.float32); bw[..., 0], bw[..., 1] = -dx, -dy
    return bw, -bw


def hp_energy(img, sigma=2.0):
    h = img - cv2.GaussianBlur(img, (0, 0), sigma)
    return float((h ** 2).mean())


def recursion(xs, a, interp, scheme, limiter, cap, flows, box=15):
    """Synthetic recursion without occlusion mask (m = a everywhere); xs list of float32 frames, flows list of (bw, fw)."""
    s = xs[0].astype(np.float32)
    yield s
    for t in range(1, len(xs)):
        bw, fw = flows[t]
        y = (1 - a) * xs[t] + a * eptp.transport(s, bw, fw, interp, scheme, limiter)
        if cap > 1:
            y3 = y if y.ndim == 3 else y[..., None]
            x3 = xs[t] if xs[t].ndim == 3 else xs[t][..., None]
            y = eptp.energy_correct(np.ascontiguousarray(y3), x3, cap, box)
            y = y if xs[t].ndim == 3 else y[..., 0]
        s = y.astype(np.float32)
        yield s


SCHEMES = {  # name: (interp, scheme, limiter, cap)
    'lin': ('lin', 'plain', True, 1.0), 'cub': ('cub', 'plain', True, 1.0), 'lz': ('lz', 'plain', True, 1.0),
    'bfecc-lin': ('lin', 'bfecc', True, 1.0), 'bfecc-lin-nolim': ('lin', 'bfecc', False, 1.0),
    'bfecc-cub': ('cub', 'bfecc', True, 1.0),
    'lin+E1.3': ('lin', 'plain', True, 1.3), 'cub+E1.3': ('cub', 'plain', True, 1.3), 'cub+E1.6': ('cub', 'plain', True, 1.6),
    'bfecc-lin+E1.3': ('lin', 'bfecc', True, 1.3),
}


# ---------------------------------------------------------------- E1
def e1():
    W = 1024; n = np.arange(W, dtype=np.float32)
    out = {'note': 'amplitude and phase of a sinusoid after N interpolated shifts by d (cv2.remap, wrap), vs closed form'}
    rows = []
    for d in (8 / 32, 16 / 32, 4 / 32):
        for period in (16, 8, 5.12, 4, 3.2, 2.56):
            k = round(W / period); w0 = 2 * np.pi * k / W  # exact bin -> periodic
            f = np.cos(w0 * n)[None].repeat(4, 0).astype(np.float32)
            bw, fw = const_flow(4, W, d, 0)
            for kind in ('lin', 'cub', 'lz'):
                Hr = response(kind, d, np.array([w0]))[0]
                for scheme in ('plain', 'bfecc'):
                    s = f.copy()
                    meas = {}
                    for N in range(1, 51):
                        s = eptp.transport(s, bw, fw, kind, scheme, limiter=False)
                        if N in (1, 10, 50):
                            z = (s[1] * np.exp(1j * w0 * (n - N * d))).mean() * 2  # complex amplitude vs exact shift
                            meas[N] = (abs(z), float(np.angle(z)))
                    Hs = Hr if scheme == 'plain' else bfecc_resp(np.array([Hr]))[0]
                    for N, (amp, ph) in meas.items():
                        rows.append(dict(d=d, period=period, omega=w0, kind=kind, scheme=scheme, N=N, amp=amp, phase=ph,
                                         amp_theory=abs(Hs) ** N, phase_theory=float(np.angle(Hs ** N))))
    out['rows'] = rows
    err = max(abs(r['amp'] - r['amp_theory']) for r in rows)
    out['max_abs_amp_error_theory_vs_measured'] = err
    # recursive steady state, translating sinusoid, input = exact translation each frame
    ss = []
    for a in (0.4, 0.6, 0.8):
        for period in (8, 4, 3.2):
            k = round(W / period); w0 = 2 * np.pi * k / W; d = 16 / 32
            xs = [np.cos(w0 * (n - t * d))[None].repeat(4, 0).astype(np.float32) for t in range(120)]
            bw, fw = const_flow(4, W, d, 0); flows = [None] + [(bw, fw)] * 119
            for kind in ('lin', 'cub'):
                for scheme in ('plain', 'bfecc'):
                    s = list(recursion(xs, a, kind, scheme, False, 1.0, flows))[-1]
                    z = (s[1] * np.exp(1j * w0 * (n - 119 * d))).mean() * 2
                    Hr = response(kind, d, np.array([w0]))[0]
                    Hr = Hr if scheme == 'plain' else bfecc_resp(np.array([Hr]))[0]
                    R = (1 - a) / (1 - a * Hr)
                    ss.append(dict(a=a, period=period, kind=kind, scheme=scheme, amp=abs(z), amp_theory=abs(R),
                                   phase=float(np.angle(z)), phase_theory=float(np.angle(R))))
    out['steady_state'] = ss
    out['max_abs_steady_error'] = max(abs(r['amp'] - r['amp_theory']) for r in ss)
    # dense curves for figures
    wgrid = np.linspace(0.01, np.pi, 200)
    out['curves'] = {f'{kind}_{scheme}_d{d}': [float(v) for v in np.abs(R if scheme == 'plain' else bfecc_resp(R))]
                     for kind in ('lin', 'cub', 'lz') for scheme in ('plain', 'bfecc') for d in (0.25, 0.5)
                     for R in [response(kind, d, wgrid)]}
    out['omega_grid'] = [float(v) for v in wgrid]
    return out


# ---------------------------------------------------------------- E2
def e2(patch):
    """Coherent texture c moving by integer pixels (perfect transport) + i.i.d. incoherent texture n_t."""
    rng = np.random.default_rng(0)
    h, w = patch.shape
    c = patch - patch.mean()
    rows = []
    for frac in (0.0, 0.5, 0.8):  # incoherent share of high-band energy
        sig_c = np.sqrt(hp_energy(c))
        for a in (0.4, 0.6, 0.8):
            for cap in (1.0, 1.3, 1.6, 10.0):
                T = 80
                noise = [cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), 0.7) for _ in range(T)]
                ns = np.sqrt(np.mean([hp_energy(z) for z in noise[:5]]))
                scale_n = 0.0 if frac == 0 else sig_c * np.sqrt(frac / (1 - frac)) / ns
                cs = [np.roll(c, t, axis=1) for t in range(T)]
                ns_ = [z * scale_n for z in noise]
                xs = [cc + nn for cc, nn in zip(cs, ns_)]
                bw, fw = const_flow(h, w, 1.0, 0.0); flows = [None] + [(bw, fw)] * (T - 1)
                ys = list(recursion(xs, a, 'lin', 'plain', True, cap, flows))
                # decompose output: coherent part = projection on c_t, rest incoherent
                ec, ei, flick_in, flick_out = [], [], [], []
                for t in range(40, T):
                    cc = cs[t]; y = ys[t]
                    beta = float((y * cc).sum() / (cc * cc).sum())
                    ec.append(beta); ei.append(float(((y - beta * cc) ** 2).mean()))
                    flick_in.append(float(((xs[t] - np.roll(xs[t - 1], 1, axis=1)) ** 2).mean()))
                    flick_out.append(float(((ys[t] - np.roll(ys[t - 1], 1, axis=1)) ** 2).mean()))
                n_var = float(np.mean([(z ** 2).mean() for z in ns_])) if frac else 0.0
                rows.append(dict(incoherent_frac=frac, a=a, cap=cap, coherent_gain=float(np.mean(ec)),
                                 incoherent_energy_ratio=(float(np.mean(ei)) / n_var) if n_var else None,
                                 theory_incoherent_ratio=(1 - a) / (1 + a),
                                 flicker_ratio=float(np.mean(flick_out) / np.mean(flick_in)) if frac else None,
                                 theory_flicker_ratio_no_correction=(1 - a) ** 2 * 2 / (1 + a) / 2))
    return {'note': 'x_t = c_t + n_t, integer motion (no interpolation); lin transport; energy correction cap varies',
            'rows': rows}


# ---------------------------------------------------------------- E3/E4
def run_translate(patch, v, T, schemes, flow_err=None, rng=None, every=(1, 10, 50, 100, 500, 1000)):
    h, w = patch.shape[:2]
    res = {}
    bw0, fw0 = const_flow(h, w, *v)
    e_ref = hp_energy(patch)
    for name, (interp, scheme, lim, cap) in schemes.items():
        s = patch.astype(np.float32).copy(); out = {}
        for t in range(1, T + 1):
            x = shift_exact(patch, v[0] * t, v[1] * t)
            bw, fw = bw0, fw0
            if flow_err is not None:
                bw, fw = flow_err(bw0, fw0, rng)
            y = 0.4 * x + 0.6 * eptp.transport(s, bw, fw, interp, scheme, lim)  # a = 0.6
            if cap > 1:
                y = eptp.energy_correct(np.ascontiguousarray(y[..., None]), x[..., None], cap)[..., 0]
            s = y.astype(np.float32)
            if t in every:
                out[t] = dict(hp_energy_ratio=hp_energy(s) / e_ref, rmse=float(np.sqrt(((s - x) ** 2).mean())),
                              overshoot=float(max(s.max() - x.max(), x.min() - s.min(), 0.0)))  # beyond the exact frame's range
        res[name] = out
    return res


def e3(patch, T=1000):
    return {'note': 'a=0.6, exact flow, input = exact translation each step; overshoot beyond the input range',
            'v=(0.5,0)': run_translate(patch, (0.5, 0.0), T, SCHEMES),
            'v=(0.375,0.21875)': run_translate(patch, (12 / 32, 7 / 32), T, SCHEMES)}


def e4(patch, T=100):
    def noisy(sig):
        def f(bw, fw, rng):
            h, w = bw.shape[:2]
            z = np.stack([cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), 3) for _ in range(2)], -1)
            z *= sig / (z.std() + 1e-8)
            return bw + z, fw - z
        return f

    def biased(b):
        return lambda bw, fw, rng: (bw + b, fw - b)
    keep = {k: SCHEMES[k] for k in ('lin', 'cub', 'bfecc-lin', 'bfecc-lin-nolim', 'cub+E1.3', 'bfecc-lin+E1.3')}
    out = {}
    for name, fe in (('exact', None), ('noise0.1', noisy(0.1)), ('noise0.3', noisy(0.3)), ('bias0.1', biased(0.1))):
        out[name] = run_translate(patch, (12 / 32, 7 / 32), T, keep, fe, np.random.default_rng(1), every=(10, 50, 100))
    return {'note': 'a=0.6, v=(0.375,0.219); flow perturbations applied to both bw and fw', 'conditions': out}


# ---------------------------------------------------------------- E5
def e5(p1, p2, T=40, cut=20):
    """Scene cut with estimated DIS flow and the occlusion check (real pipeline, eptp.propagate)."""
    eptp.BORDER = cv2.BORDER_REFLECT
    frames = []
    for t in range(T):
        src = p1 if t < cut else p2
        img = shift_exact(src, 0.75 * t, 0.25 * t)
        frames.append(np.clip(img, 0, 255).astype(np.uint8)[..., None].repeat(3, -1))
    out = {}
    for name, (interp, scheme, lim, cap) in SCHEMES.items():
        ys = list(eptp.propagate(frames, 0.6, interp, scheme, lim, cap))
        old = []
        for t in range(cut, min(cut + 8, T)):
            ghost = ys[t][..., 0] - frames[t][..., 0].astype(np.float32)
            old.append(float(np.sqrt((ghost ** 2).mean())))
        out[name] = {'rmse_to_new_scene_after_cut': old}
    eptp.BORDER = cv2.BORDER_WRAP
    return {'note': 'a=0.6, scene cut at t=20; rmse of the output to the new scene for 8 frames after the cut', 'rows': out}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('out', type=Path)
    p.add_argument('--gt', nargs=2, required=True, help='two natural grayscale source frames (dev set)')
    p.add_argument('--only', nargs='*')
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    def periodic(p):  # mirror tiling: continuous periodic image, so the exact Fourier shift has no seam ringing
        return np.block([[p, p[:, ::-1]], [p[::-1], p[::-1, ::-1]]]).astype(np.float32)
    g1 = periodic(cv2.imread(args.gt[0], cv2.IMREAD_GRAYSCALE)[200:328, 400:528])
    g2 = periodic(cv2.imread(args.gt[1], cv2.IMREAD_GRAYSCALE)[200:328, 400:528])
    jobs = {'E1': lambda: e1(), 'E2': lambda: e2(g1), 'E3': lambda: e3(g1), 'E4': lambda: e4(g1), 'E5': lambda: e5(g1, g2)}
    for k, f in jobs.items():
        if args.only and k not in args.only:
            continue
        r = f()
        (args.out / f"{k}.json").write_text(json.dumps(r, indent=1, default=float))
        print(k, 'done', flush=True)


if __name__ == '__main__':
    main()
