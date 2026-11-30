"""E9 (post hoc): out-of-sample prediction of the incoherent energy and of the ground-truth-relative temporal error.

Same controlled sequences as E6 (REDS4 011 region, exact translation v1/v2, 400 frames, official Real-ESRGAN). In scene-aligned
Fourier coordinates the ground truth is static, so the output error is e_t = (R-1)g + Rb + nu_t and its temporal difference is
nu_t - nu_{t-1}: persistent (coherent) error contributes nothing to the temporal error.

Texture statistics (mean, autocovariance C(d) = E[n_t conj n_{t-d}]) are ESTIMATED on frames 100-199 and the predictions are
TESTED on frames 200-399 (and, for transfer, statistics of one velocity predict the other). With x = aH:
  V      = (1-a)^2/(1-|x|^2) * [C(0) + 2 Re sum_{d>=1} C(d) conj(x)^d]                      (incoherent energy)
  E_time = 2V - 2 Re( x V + (1-a)^2 sum_{j>=0} conj(x)^j C(j+1) )                            (L2 temporal error)
Models for C(d): i.i.d. (C(d)=0, d>=1), AR(1) (C(d)=rho^d C(0)), AR(2) (complex Yule-Walker, recursion), empirical (d<=K).
Measured: the exact spectral recursion (equivalent to the linear transport, E6 P1) on the generator's spectra.
usage: oos_check.py SRC_PNG WEIGHTS OUT_JSON"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

R_ = Path(__file__).resolve().parent
sys.path.insert(0, str(R_))
import steady_state as E  # noqa: E402

K = 30          # empirical autocovariance lags
LMAX = 400      # truncation of the infinite sums for the parametric models
EST, TEST = (100, 200), (200, 400)
SCHEMES = {'L': ('lin', 'plain'), 'B': ('lin', 'bfecc'), 'OGc': ('lin', 'ogwmc')}
AS = (0.4, 0.6, 0.8)


def autocov(A, lo, hi, kmax):
    mean = sum(A[t].astype(np.complex128) for t in range(lo, hi)) / (hi - lo)
    N = [A[t] - mean for t in range(lo, hi)]
    C = [sum((N[t] * np.conj(N[t - d])) for t in range(d, len(N))) / (len(N) - d) for d in range(kmax + 1)]
    return mean, np.array(C)


def model_C(C, kind):
    """autocovariance sequence of length LMAX+1 under each model, from the estimated C(0..K)"""
    out = np.zeros((LMAX + 1,) + C.shape[1:], np.complex128)
    out[0] = C[0]
    if kind == 'iid':
        return out
    if kind == 'ar1':
        rho = C[1] / np.maximum(np.abs(C[0]), 1e-12)
        for d in range(1, LMAX + 1):
            out[d] = out[d - 1] * rho
        return out
    if kind == 'ar2':  # complex Yule-Walker: C1 = p1 C0 + p2 conj(C1); C2 = p1 C1 + p2 C0
        c0, c1, c2 = C[0], C[1], C[2]
        det = c0 * c0 - np.abs(c1) ** 2
        det = np.where(np.abs(det) < 1e-12, 1e-12, det)
        p1 = (c1 * c0 - np.conj(c1) * c2) / det
        p2 = (c2 * c0 - c1 * c1) / det
        out[1] = c1
        for d in range(2, LMAX + 1):
            out[d] = p1 * out[d - 1] + p2 * out[d - 2]
            out[d] = np.where(np.abs(out[d]) > np.abs(c0), 0, out[d])  # guard against unstable fits
        return out
    if kind == 'emp':
        out[:K + 1] = C[:K + 1]
        return out
    raise ValueError(kind)


def predict(Cm, a, H):
    x = a * H
    xp = np.ones_like(x); s1 = np.zeros_like(x); s2 = np.zeros_like(x)
    for d in range(LMAX):
        # s1 = sum_{d>=1} C(d) conj(x)^d ; s2 = sum_{j>=0} conj(x)^j C(j+1)
        s2 += xp * Cm[d + 1]
        xp = xp * np.conj(x)
        s1 += Cm[d + 1] * xp
    V = (1 - a) ** 2 / (1 - np.abs(x) ** 2) * np.real(Cm[0] + 2 * s1)
    Et = 2 * V - 2 * np.real(x * V + (1 - a) ** 2 * s2)
    return V, Et


def main():
    src, wpath, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    T = 400
    assert hashlib.sha256(wpath.read_bytes()).hexdigest() == E.SHA256
    net = E.RRDBNet().eval().cuda()
    net.load_state_dict(torch.load(wpath, map_location='cpu', weights_only=True)['params_ema'], strict=True)
    img = E.cv2.imread(src, E.cv2.IMREAD_COLOR)[200:368, 400:720].astype(np.float32)
    P = np.concatenate([np.concatenate([img, img[:, ::-1]], 1), np.concatenate([img[::-1], img[::-1, ::-1]], 1)], 0)
    shape = P.shape[:2]; B = E.bands(shape)
    fy, fx = np.fft.fftfreq(shape[0])[:, None], np.fft.fftfreq(shape[1])[None]
    data = {}
    for vn, v in E.VELOCITIES.items():
        xs = E.generate(P, v, T, net, 'cuda')
        align = [np.exp(2j * np.pi * (fx * v[0] + fy * v[1]) * t) for t in range(T)]
        data[vn] = [(np.fft.fft2(E.luma(x.astype(np.float32))) * align[t]).astype(np.complex64) for t, x in enumerate(xs)]
        print(vn, 'generated', flush=True)
    stats = {vn: autocov(A, *EST, K)[1] for vn, A in data.items()}
    stats_in = {vn: autocov(A, 100, 400, K)[1] for vn, A in data.items()}
    res = {'band_edges': E.EDGES.tolist(), 'cells': []}
    for vn, A in data.items():
        for name, (kind, scheme) in SCHEMES.items():
            H = E.hrel(kind, scheme, E.VELOCITIES[vn], shape)
            for a in AS:
                x = a * H
                S = A[0].astype(np.complex128); outs = []
                for t in range(1, T):
                    S = (1 - a) * A[t] + x * S
                    if t >= TEST[0] - 1:
                        outs.append(S.copy())
                test = outs[1:]  # frames 200..399
                mean = sum(test) / len(test)
                Vm = sum(np.abs(s - mean) ** 2 for s in test) / len(test)
                Em = sum(np.abs(outs[i] - outs[i - 1]) ** 2 for i in range(1, len(outs))) / (len(outs) - 1)
                for split, st in (('in_sample', stats_in[vn]), ('out_of_sample', stats[vn]),
                                  ('transfer', stats['v2' if vn == 'v1' else 'v1'])):
                    for mk in ('iid', 'ar1', 'ar2', 'emp'):
                        Vp, Ep = predict(model_C(st, mk), a, H)
                        for bi, bm in enumerate(B):
                            if E.EDGES[bi] < 0.1 - 1e-9:
                                continue
                            res['cells'].append({'v': vn, 'scheme': name, 'a': a, 'split': split, 'model': mk, 'band': bi,
                                                 'err_V': float(abs(Vp[bm].sum() / Vm[bm].sum() - 1)),
                                                 'err_Etime': float(abs(Ep[bm].sum() / Em[bm].sum() - 1))})
            print(vn, name, 'done', flush=True)
    summ = {}
    for split in ('in_sample', 'out_of_sample', 'transfer'):
        for mk in ('iid', 'ar1', 'ar2', 'emp'):
            c = [r for r in res['cells'] if r['split'] == split and r['model'] == mk]
            summ[f'{split}/{mk}'] = {'median_err_V': float(np.median([r['err_V'] for r in c])),
                                     'p90_err_V': float(np.percentile([r['err_V'] for r in c], 90)),
                                     'median_err_Etime': float(np.median([r['err_Etime'] for r in c])),
                                     'p90_err_Etime': float(np.percentile([r['err_Etime'] for r in c], 90)), 'n': len(c)}
    res['summary'] = summ
    out.write_text(json.dumps(res, indent=1))
    for k, v in summ.items():
        print(k, {a: round(b, 4) for a, b in v.items()})


if __name__ == '__main__':
    main()
