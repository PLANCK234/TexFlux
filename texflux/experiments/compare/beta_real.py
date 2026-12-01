"""Stable hallucination on real video (post hoc, CPU only, no inference).

For the unfiltered generator output x_t (a = 0) and the ground truth g_t of validation B, per radial frequency band:
  gamma = Re<X,G>/|G|^2  (regression of the output on the truth), beta = gamma - 1  (component of the error along the truth,
          the real-video counterpart of beta_eff in E8),
  rho   = Re<X,G>/(|X||G|),  kappa = |X|^2/|G|^2  (energy the generator puts in the band, relative to the truth).
Persistence: in three band groups, the part of the output orthogonal to the truth, h_t = x_t - gamma_t g_t, is warped from frame
t-1 to t along DIS flow computed on the ground truth and correlated with h_t on forward-backward-consistent pixels. The same is
done for the truth itself; pi = c_h / c_g is how persistent the wrong texture is relative to real texture under the same warp.
Luma (BT.601), 4-pixel crop, separable Tukey window (0.2) applied identically to output and truth.
usage: beta_real.py VAL6_ROOT OUT_JSON"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

GROUPS = {'rdg': ['mild', 'hard', 'unseen'], 'rrdb': ['mild', 'hard'], 'resrgan': ['mild', 'hard']}
DIRS = {'rdg': 'rdgcvt', 'rrdb': 'ftrrdb', 'resrgan': 'resrgan'}
EDGES = np.linspace(0, 0.5, 11)
PGROUPS = {'observable': (0.05, 0.125), 'erased_mid': (0.125, 0.25), 'erased_high': (0.25, 0.5)}  # x4: LR Nyquist 0.125
CROP, BORDER = 4, 16


def luma(img):
    img = img.astype(np.float32)
    return 0.114 * img[..., 0] + 0.587 * img[..., 1] + 0.299 * img[..., 2]


def tukey(n, alpha=0.2):
    w = np.ones(n); m = int(alpha * (n - 1) / 2)
    r = np.arange(m)
    w[:m] = 0.5 * (1 + np.cos(np.pi * (2 * r / (alpha * (n - 1)) - 1)))
    w[n - m:] = w[:m][::-1]
    return w


def read(d):
    return [cv2.imread(str(p)) for p in sorted(Path(d).glob('*.png'))]


def corr(a, b, m):
    a, b = a[m] - a[m].mean(), b[m] - b[m].mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))


def scene(args):
    root, gdir, clip = args
    cv2.setNumThreads(1)
    gt, x = read(root / 'gt' / clip), read(root / gdir / clip)
    assert len(gt) == len(x) and len(gt) > 1, (gdir, clip)
    gl = [luma(f)[CROP:-CROP, CROP:-CROP] for f in gt]; xl = [luma(f)[CROP:-CROP, CROP:-CROP] for f in x]
    H, W = gl[0].shape
    win = np.outer(tukey(H), tukey(W))
    fy, fx = np.fft.fftfreq(H)[:, None], np.fft.fftfreq(W)[None]
    f = np.sqrt(fx ** 2 + fy ** 2)
    bands = [(f > max(lo, 1e-9)) & (f <= hi) for lo, hi in zip(EDGES[:-1], EDGES[1:])]
    pmask = {k: (f > lo) & (f <= hi) for k, (lo, hi) in PGROUPS.items()}
    cross = np.zeros(len(bands)); gg = np.zeros(len(bands)); xx = np.zeros(len(bands))
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    gy, gxx = np.mgrid[0:H, 0:W].astype(np.float32)
    inner = np.zeros((H, W), bool); inner[BORDER:-BORDER, BORDER:-BORDER] = True
    pers = {k: {'c_g': [], 'c_h': [], 'c_x': []} for k in PGROUPS}
    prev = None
    for t in range(len(gl)):
        G, X = np.fft.fft2(gl[t] * win), np.fft.fft2(xl[t] * win)
        c, a, b = np.real(np.conj(G) * X), np.abs(G) ** 2, np.abs(X) ** 2
        for i, bm in enumerate(bands):
            cross[i] += c[bm].sum(); gg[i] += a[bm].sum(); xx[i] += b[bm].sum()
        cur = {}
        for k, m in pmask.items():
            gam = c[m].sum() / a[m].sum()
            Gk, Xk = G * m, X * m
            cur[k] = (np.real(np.fft.ifft2(Gk)), np.real(np.fft.ifft2(Xk - gam * Gk)), np.real(np.fft.ifft2(Xk)))
        if prev is not None:
            u8p, u8c = np.clip(gl[t - 1], 0, 255).astype(np.uint8), np.clip(gl[t], 0, 255).astype(np.uint8)
            fb = dis.calc(u8c, u8p, None)   # t -> t-1
            ff = dis.calc(u8p, u8c, None)   # t-1 -> t
            mx, my = gxx + fb[..., 0], gy + fb[..., 1]
            back = cv2.remap(ff, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            ok = inner & (np.linalg.norm(fb + back, axis=-1) < 0.5) & (mx >= 0) & (mx <= W - 1) & (my >= 0) & (my <= H - 1)
            for k in PGROUPS:
                for j, name in enumerate(('c_g', 'c_h', 'c_x')):
                    w = cv2.remap(prev[k][j].astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    pers[k][name].append(corr(cur[k][j], w, ok))
        prev = cur
    out = {'beta': (cross / gg - 1).tolist(), 'rho': (cross / np.sqrt(xx * gg)).tolist(), 'kappa': (xx / gg).tolist(),
           'persistence': {k: {n: float(np.mean(v)) for n, v in d.items()} for k, d in pers.items()}}
    for k, d in out['persistence'].items():
        d['pi'] = d['c_h'] / d['c_g']
    return out


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    if out.exists():
        sys.exit(f'{out} exists')
    clips = sorted(p.name for p in (root / 'gt').iterdir())
    jobs = [(g, lv, c) for g, lvs in GROUPS.items() for lv in lvs for c in clips]
    with Pool(12) as pool:
        res = pool.map(scene, [(root, f'{DIRS[g]}_{lv}', c) for g, lv, c in jobs], chunksize=1)
    per = {}
    for (g, lv, c), r in zip(jobs, res):
        per.setdefault(f'{g}_{lv}', {})[c] = r
    summ = {}
    for key, d in per.items():
        B = np.array([v['beta'] for v in d.values()]); R = np.array([v['rho'] for v in d.values()])
        K = np.array([v['kappa'] for v in d.values()])
        s = {'n_scenes': len(d), 'beta_median': np.median(B, 0).round(3).tolist(),
             'beta_q25': np.quantile(B, .25, 0).round(3).tolist(), 'beta_q75': np.quantile(B, .75, 0).round(3).tolist(),
             'rho_median': np.median(R, 0).round(3).tolist(), 'kappa_median': np.median(K, 0).round(3).tolist(),
             'scenes_beta_below_-0.5': (B < -0.5).sum(0).tolist(), 'persistence': {}}
        for k in PGROUPS:
            P = {n: np.array([v['persistence'][k][n] for v in d.values()]) for n in ('c_g', 'c_h', 'c_x', 'pi')}
            s['persistence'][k] = {n + '_median': round(float(np.median(a)), 3) for n, a in P.items()}
            s['persistence'][k]['pi_q25'] = round(float(np.quantile(P['pi'], .25)), 3)
            s['persistence'][k]['pi_q75'] = round(float(np.quantile(P['pi'], .75)), 3)
        summ[key] = s
    out.write_text(json.dumps({'band_edges_cyc_per_px': EDGES.tolist(), 'persistence_groups': PGROUPS,
                               'summary': summ, 'per_scene': per}, indent=1))
    for k, s in summ.items():
        print(k, 'beta', s['beta_median'], 'pi', {g: s['persistence'][g]['pi_median'] for g in PGROUPS})


if __name__ == '__main__':
    main()
