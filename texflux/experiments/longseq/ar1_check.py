"""E6b: does the correlated-texture model (Prop. 5, Lean: TexFlux.correlated_variance) explain the incoherent residual that the
i.i.d. model (Prop. 4) under-predicts by 1.5-2x (E6, P3)?

Same sequences as E6 (steady_state.py: REDS4 011 region, exact translation v1/v2, 400 frames, official Real-ESRGAN).
Per spatial frequency k, in scene-aligned coordinates (steady window [warm, T)):
  N_t(k) = A_t(k) - mean_t A_t(k),   rho(k) = sum_t N_t conj(N_{t-1}) / sum_t |N_t|^2   (lag-1 correlation, complex)
Predictions of the incoherent output/input energy ratio per frequency (x = a H(k), z = x conj(rho)):
  iid   (1-a)^2 / (1 - |x|^2)
  AR(1) (1-a)^2 (1 - |z|^2) / ((1 - |x|^2) |1 - z|^2)
compared, band by band (weights |N|^2), with the measured ratio of the actual (nonlinear for B) propagation.
Also reported: energy explained by the closed-form model, 1 - |E_out - (|R|^2 E_coh + E_inc,linear)| / E_out per band.
usage: ar1_check.py SRC_PNG WEIGHTS OUT_JSON
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

R = Path(__file__).resolve().parent
sys.path.insert(0, str(R))
import steady_state as E  # noqa: E402  (sets up paths, eptp, synth; installs transports_ext)
sys.path.insert(0, str(R.parents[1] / 'eptp'))
import transports_more  # noqa: E402

transports_more.install()  # boundary-consistent limiter for the periodic sequence (see transports_more._morph)
SCHEMES = {'L': ('lin', 'plain'), 'B': ('lin', 'bfecc'), 'OGc': ('lin', 'ogwmc')}
AS = (0.4, 0.6, 0.8)


def main():
    src, wpath, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    T, warm = 400, 100
    assert hashlib.sha256(wpath.read_bytes()).hexdigest() == E.SHA256
    net = E.RRDBNet().eval().cuda()
    net.load_state_dict(torch.load(wpath, map_location='cpu', weights_only=True)['params_ema'], strict=True)
    img = E.cv2.imread(src, E.cv2.IMREAD_COLOR)[200:368, 400:720].astype(np.float32)
    P = np.concatenate([np.concatenate([img, img[:, ::-1]], 1), np.concatenate([img[::-1], img[::-1, ::-1]], 1)], 0)
    shape = P.shape[:2]; B = E.bands(shape)
    fy, fx = np.fft.fftfreq(shape[0])[:, None], np.fft.fftfreq(shape[1])[None]
    res = {'band_edges': E.EDGES.tolist(), 'results': {}}
    for vn, v in E.VELOCITIES.items():
        xs = E.generate(P, v, T, net, 'cuda')
        align = [np.exp(2j * np.pi * (fx * v[0] + fy * v[1]) * t) for t in range(T)]
        A = [(np.fft.fft2(E.luma(x.astype(np.float32))) * align[t]).astype(np.complex64) for t, x in enumerate(xs)]
        acc = E.Acc(shape)
        for t in range(warm, T):
            acc.add(A[t])
        Abar = acc.mean(); Ninc = acc.inc_power()
        cross = np.zeros(shape, np.complex128)
        for t in range(warm + 1, T):
            cross += (A[t] - Abar) * np.conj(A[t - 1] - Abar)
        rho = cross / np.maximum(Ninc, 1e-12)
        bw, fw = E.synth.const_flow(*shape, *v)
        rv = {'rho_abs_band': [float((np.abs(rho[b]) * Ninc[b]).sum() / Ninc[b].sum()) for b in B]}
        for name, (kind, scheme) in SCHEMES.items():
            H = E.hrel(kind, scheme, v, shape)
            for a in AS:
                x = a * H; z = x * np.conj(rho)
                iid = (1 - a) ** 2 / (1 - np.abs(x) ** 2)
                ar1 = (1 - a) ** 2 * (1 - np.abs(z) ** 2) / ((1 - np.abs(x) ** 2) * np.abs(1 - z) ** 2)
                Rc = (1 - a) / (1 - x)
                accO, accP = E.Acc(shape), E.Acc(shape)
                s = xs[0].astype(np.float32); S = A[0].astype(np.complex128)
                for t in range(1, T):
                    s = ((1 - a) * xs[t] + a * E.eptp.transport(s, bw, fw, kind, scheme, True)).astype(np.float32)
                    S = (1 - a) * A[t] + x * S
                    if t >= warm:
                        accO.add(np.fft.fft2(E.luma(s)) * align[t]); accP.add(S)
                Minc = accO.inc_power(); Pinc = accP.inc_power()
                Eout = accO.p  # sum_t |O_t|^2
                row = {k: [] for k in ('meas', 'iid', 'ar1', 'linear', 'err_iid', 'err_ar1', 'energy_explained')}
                for b in B:
                    w = Ninc[b]
                    m = Minc[b].sum() / w.sum()
                    pi, pa = (iid[b] * w).sum() / w.sum(), (ar1[b] * w).sum() / w.sum()
                    row['meas'].append(float(m)); row['iid'].append(float(pi)); row['ar1'].append(float(pa))
                    row['linear'].append(float(Pinc[b].sum() / w.sum()))
                    row['err_iid'].append(float(abs(pi / m - 1))); row['err_ar1'].append(float(abs(pa / m - 1)))
                    model = accO.n * (np.abs(Rc[b]) ** 2 * np.abs(Abar[b]) ** 2).sum() + Pinc[b].sum()
                    row['energy_explained'].append(float(1 - abs(Eout[b].sum() - model) / Eout[b].sum()))
                rv[f'{name}_a{a}'] = row
            print(vn, name, 'done', flush=True)
        res['results'][vn] = rv
    out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
