"""RDG-K: uncertainty-aware temporal fusion of a restorer and an ensemble of detail generators (per-pixel Kalman filter).

Every frame of generated detail is treated as a noisy measurement of the true frame, and its noise is estimated, not assumed:

    r_k,t = HP(G_k,t) - HP(R_t)                     detail added by generator k (k = 1..K, K >= 2 independently trained seeds)
    z_t   = mean_k r_k,t                            ensemble detail
    V_t   = c * box(var_k r_k,t) / K + v_r          measurement variance: ensemble disagreement (+ a floor for the restorer)
    s_t   = max(box(z_t^2) - V_t, 0) / (... + V_t)  optional Wiener shrinkage of z toward 0 where it is mostly noise (--shrink)
    Z_t   = R_t + gain * s_t * z_t                  measurement

State x_t (full frame) and its variance P_t follow the motion of the restorer (DIS flow on R, forward-backward occlusion test):

    prediction  x^ = warp(x_{t-1}),  P^ = warp(P_{t-1}) + Q_t,   Q_t = q * box((R_t - warp(R_{t-1}))^2) + q_0, occluded: P^ = inf
    update      K = P^ / (P^ + V_t),  x_t = x^ + K (Z_t - x^),  P_t = (1 - K) P^

So the filter averages over time exactly where the generators disagree (hallucinated, frame-independent texture) and the restored
content is static; it follows the current frame where the restorer itself sees change or the flow fails. RDG-S (stabilize.py) is
the special case of a constant gain. Variances are luma maps (mean over channels) in 8-bit units squared.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'vsr_reproduction'))
from benchmark import read_dir  # noqa: E402

from fuse import flow, highpass, occlusion_mask, warp  # noqa: E402


def box(x, k):
    return cv2.blur(x, (k, k)) if k > 1 else x


def kalman_fused(restored, generated, sigma=4.0, gain=1.25, c=1.0, v_r=4.0, q=1.0, q0=1.0, k=7, shrink=False):
    """Yield uint8 BGR frames. ``restored``: list of frames; ``generated``: list (one per generator) of equally long lists."""
    n_gen = len(generated)
    if n_gen < 2:
        raise ValueError('need at least two generators to estimate the measurement variance')
    x = p = None
    for t, rt in enumerate(restored):
        r = rt.astype(np.float32)
        hr = highpass(r, sigma)
        ds = np.stack([highpass(g[t], sigma) - hr for g in generated])
        z = ds.mean(0)
        var = box(ds.var(0, ddof=1).mean(-1), k) / n_gen  # variance of the ensemble mean, luma map
        v = c * gain ** 2 * var + v_r
        if shrink:
            sig = np.maximum(box((gain * z).mean(-1) ** 2, k) - c * gain ** 2 * var, 0)
            z = z * (sig / (sig + c * gain ** 2 * var + 1e-6))[..., None]
        meas = r + gain * z
        if x is None:
            x, p = meas, v.copy()
        else:
            prev_r = restored[t - 1]
            bw, fw = flow(rt, prev_r), flow(prev_r, rt)
            occ = occlusion_mask(bw, fw)
            res = (r - warp(prev_r.astype(np.float32), bw)).mean(-1)
            ph = warp(p, bw) + q * box(res ** 2, k) + q0
            ph[occ] = 1e9
            kg = ph / (ph + v)
            xh = warp(x, bw)
            x = xh + kg[..., None] * (meas - xh)
            p = (1 - kg) * ph
        yield np.clip(np.rint(x), 0, 255).astype(np.uint8)


def main():
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pa.add_argument('--restored-root', type=Path, required=True)
    pa.add_argument('--generated-roots', type=Path, nargs='+', required=True)
    pa.add_argument('--clips', nargs='+', required=True)
    pa.add_argument('--sigma', type=float, default=4.0)
    pa.add_argument('--gain', type=float, default=1.25)
    pa.add_argument('--c', type=float, default=1.0)
    pa.add_argument('--v-r', type=float, default=4.0)
    pa.add_argument('--q', type=float, default=1.0)
    pa.add_argument('--q0', type=float, default=1.0)
    pa.add_argument('--box', type=int, default=7)
    pa.add_argument('--shrink', action='store_true')
    pa.add_argument('--out-root', type=Path, required=True)
    a = pa.parse_args()
    for clip in a.clips:
        out = a.out_root / clip
        out.mkdir(parents=True, exist_ok=False)
        frames = kalman_fused(read_dir(a.restored_root / clip), [read_dir(g / clip) for g in a.generated_roots], a.sigma, a.gain,
                              a.c, a.v_r, a.q, a.q0, a.box, a.shrink)
        for i, f in enumerate(frames, 1):
            cv2.imwrite(str(out / f'{i:06d}.png'), f)
        print(clip, i, 'frames', flush=True)


if __name__ == '__main__':
    main()
