"""E8 (post hoc): when does propagation reduce the error to the ground truth?  Same controlled sequences as E6 (REDS4 011 region,
exact translation v1/v2, 400 frames, official Real-ESRGAN), where the ground truth g is exactly known.

Model per spatial frequency, scene-aligned coordinates: x_t = g + b + n_t (g true texture, b persistent generator bias,
n_t zero-mean, temporally correlated). With transport response H and weight a (R = (1-a)/(1-aH), x = aH, z = x conj(rho)):
    E(a) = |(R-1) g + R b|^2 + V(a),   V(a) = (1-a)^2 s2 (1-|z|^2) / ((1-|x|^2) |1-z|^2),   E(0) = |b|^2 + s2.
'measured' E(a): the exact spectral recursion on the real generator spectra (equivalent to the linear transport, E6 P1), error to
the true spectrum g, mean over the steady window. Weights:
  fixed a in a grid; per-frequency oracle a*(k) (argmin measured); per-frequency plug-in a(k) from OBSERVABLES only, assuming
  b = 0 (coherent part taken as true texture: g := mean_t x_t) with the AR(1) law for V.
Reports luma PSNR (Parseval) of each choice and per-band predicted vs measured E(a). Bilinear transport.
usage: benefit_check.py SRC_PNG WEIGHTS OUT_JSON"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

R_ = Path(__file__).resolve().parent
sys.path.insert(0, str(R_))
import steady_state as E  # noqa: E402

AGRID = np.round(np.linspace(0, 0.95, 20), 4)


def main():
    src, wpath, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    T, warm = 400, 100
    assert hashlib.sha256(wpath.read_bytes()).hexdigest() == E.SHA256
    net = E.RRDBNet().eval().cuda()
    net.load_state_dict(torch.load(wpath, map_location='cpu', weights_only=True)['params_ema'], strict=True)
    img = E.cv2.imread(src, E.cv2.IMREAD_COLOR)[200:368, 400:720].astype(np.float32)
    P = np.concatenate([np.concatenate([img, img[:, ::-1]], 1), np.concatenate([img[::-1], img[::-1, ::-1]], 1)], 0)
    shape = P.shape[:2]; npix = shape[0] * shape[1]; B = E.bands(shape)
    fy, fx = np.fft.fftfreq(shape[0])[:, None], np.fft.fftfreq(shape[1])[None]
    res = {'a_grid': AGRID.tolist(), 'band_edges': E.EDGES.tolist(), 'results': {}}
    for vn, v in E.VELOCITIES.items():
        xs = E.generate(P, v, T, net, 'cuda')
        align = [np.exp(2j * np.pi * (fx * v[0] + fy * v[1]) * t) for t in range(T)]
        A = [(np.fft.fft2(E.luma(x.astype(np.float32))) * align[t]).astype(np.complex64) for t, x in enumerate(xs)]
        G = np.zeros(shape, np.complex128)
        for t in range(warm, T):
            gt = np.clip(np.rint(E.synth.shift_exact(P, v[0] * t, v[1] * t)), 0, 255).astype(np.float32)
            G += np.fft.fft2(E.luma(gt)) * align[t]
        g = G / (T - warm)
        acc = E.Acc(shape)
        for t in range(warm, T):
            acc.add(A[t])
        xbar = acc.mean(); s2 = acc.inc_power() / acc.n
        cross = np.zeros(shape, np.complex128)
        for t in range(warm + 1, T):
            cross += (A[t] - xbar) * np.conj(A[t - 1] - xbar)
        rho = cross / np.maximum(acc.inc_power(), 1e-12)
        b = xbar - g
        H = E.hrel('lin', 'plain', v, shape)
        meas, pred, plug = [], [], []
        for a in AGRID:
            x = a * H; z = x * np.conj(rho); Rc = (1 - a) / (1 - x)
            V = (1 - a) ** 2 * s2 * (1 - np.abs(z) ** 2) / ((1 - np.abs(x) ** 2) * np.abs(1 - z) ** 2)
            pred.append(np.abs((Rc - 1) * g + Rc * b) ** 2 + V)
            plug.append(np.abs((Rc - 1) * xbar) ** 2 + V)  # observables only, assumes b = 0
            S = A[0].astype(np.complex128); m = np.zeros(shape)
            for t in range(1, T):
                S = (1 - a) * A[t] + x * S
                if t >= warm:
                    m += np.abs(S - g) ** 2
            meas.append(m / (T - warm))
        meas, pred, plug = np.array(meas), np.array(pred), np.array(plug)

        def psnr(err_per_freq):  # luma PSNR of the steady-state output from per-frequency squared errors (Parseval)
            return float(10 * np.log10(255 ** 2 / (err_per_freq.sum() / npix ** 2)))
        ia_or = meas.argmin(0); ia_pl = plug.argmin(0)
        idx = np.arange(meas.shape[1])[:, None], np.arange(meas.shape[2])[None]
        rv = {'psnr_fixed_a': [psnr(meas[i]) for i in range(len(AGRID))],
              'psnr_oracle_per_freq': psnr(meas[ia_or, idx[0], idx[1]]),
              'psnr_plugin_per_freq': psnr(meas[ia_pl, idx[0], idx[1]]),
              'psnr_no_propagation': psnr(meas[0]),
              'pred_vs_meas_rel_err_total': [float(abs(pred[i].sum() / meas[i].sum() - 1)) for i in range(len(AGRID))],
              'band': {}}
        for bi, bm in enumerate(B):
            rv['band'][bi] = {'meas': [float(meas[i][bm].sum()) for i in range(len(AGRID))],
                              'pred': [float(pred[i][bm].sum()) for i in range(len(AGRID))],
                              'a_star_meas': float(AGRID[np.argmin([meas[i][bm].sum() for i in range(len(AGRID))])]),
                              'a_star_plugin': float(AGRID[np.argmin([plug[i][bm].sum() for i in range(len(AGRID))])]),
                              'beta_eff': float(np.real((np.conj(g[bm]) * b[bm]).sum()) / (np.abs(g[bm]) ** 2).sum()),
                              'noise_to_signal': float(s2[bm].sum() / (np.abs(g[bm]) ** 2).sum()),
                              'rho1': float((np.real(rho[bm]) * s2[bm]).sum() / s2[bm].sum()),
                              'b_sq_over_g': float((np.abs(b[bm]) ** 2).sum() / (np.abs(g[bm]) ** 2).sum()),
                              'h_mean': float((np.abs(H[bm]) * np.abs(g[bm]) ** 2).sum() / (np.abs(g[bm]) ** 2).sum()),
                              'gain_a08_vs_none': float(meas[int(np.argmin(np.abs(AGRID - 0.8)))][bm].sum() / meas[0][bm].sum())}
        res['results'][vn] = rv
        print(vn, 'PSNR no-prop %.3f' % rv['psnr_no_propagation'], 'best fixed %.3f at a=%.2f' % (max(rv['psnr_fixed_a']), AGRID[int(np.argmax(rv['psnr_fixed_a']))]),
              'oracle per-freq %.3f' % rv['psnr_oracle_per_freq'], 'plug-in per-freq %.3f' % rv['psnr_plugin_per_freq'],
              'pred/meas err max %.4f' % max(rv['pred_vs_meas_rel_err_total']), flush=True)
    out.write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
