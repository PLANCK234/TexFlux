"""Does the disagreement between two diffusion samples tell where the diffusion output is wrong? (no ground truth needed at test time)

Per HR patch (luma, P x P), for two STAR samples s1, s2 of the same input, the ground truth g and a regression output r:
  d       = mean |s1 - s2|                       sample disagreement (computable without g)
  err_s   = mean |s1 - g|,  err_r = mean |r - g|
  worse   = err_s > err_r                        the generative output is worse than the regression one here
  flicker = mean |(s1_t - s1_{t-1}) - (g_t - g_{t-1})|   temporal error of s1
Reported: Spearman correlations and the AUROC of d for ``worse``, next to a GT-free baseline that only measures texture
(local gradient energy of r), and the PSNR of the two-sample mean.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import rankdata, spearmanr


def luma(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR).astype(np.float32)
    return 0.114 * img[..., 0] + 0.587 * img[..., 1] + 0.299 * img[..., 2]


def frames(folder):
    return sorted(f for f in Path(folder).iterdir() if f.suffix == '.png')


def pool(x, p):
    h, w = (x.shape[0] // p) * p, (x.shape[1] // p) * p
    return x[:h, :w].reshape(h // p, p, w // p, p).mean((1, 3)).ravel()


def auroc(score, label):
    r = rankdata(score)
    n1 = label.sum()
    n0 = len(label) - n1
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def psnr(a, b):
    return 10 * np.log10(255 ** 2 / np.mean((a - b) ** 2))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--gt', type=Path, required=True)
    p.add_argument('--s1', type=Path, required=True)
    p.add_argument('--s2', type=Path, required=True)
    p.add_argument('--reg', type=Path, required=True, help='regression output (e.g. fine-tuned EDVR)')
    p.add_argument('--clips', nargs='+', default=['000', '011', '015'])
    p.add_argument('--patch', type=int, default=16)
    p.add_argument('--crop', type=int, default=8)
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    c, rows, report = args.crop, {k: [] for k in ('d', 'err_s', 'err_r', 'tex', 'flick', 'd_t', 'clip')}, {'psnr': {}}
    for clip in args.clips:
        fs = [frames(args.gt / clip), frames(args.s1 / clip), frames(args.s2 / clip), frames(args.reg / clip)]
        n = min(map(len, fs))
        ps = {'s1': [], 's2': [], 'mean': [], 'reg': []}
        prev = None
        for i in range(n):
            g, s1, s2, r = (luma(f[i])[c:-c, c:-c] for f in fs)
            gy, gx = np.gradient(cv2.GaussianBlur(r, (0, 0), 1.0))
            rows['d'].append(pool(np.abs(s1 - s2), args.patch))
            rows['err_s'].append(pool(np.abs(s1 - g), args.patch))
            rows['err_r'].append(pool(np.abs(r - g), args.patch))
            rows['tex'].append(pool(np.hypot(gx, gy), args.patch))
            rows['clip'].append(np.full(rows['d'][-1].shape, clip))
            if prev is not None:
                rows['flick'].append(pool(np.abs((s1 - prev[0]) - (g - prev[1])), args.patch))
                rows['d_t'].append(rows['d'][-1])
            prev = (s1, g)
            for k, v in (('s1', s1), ('s2', s2), ('mean', (s1 + s2) / 2), ('reg', r)):
                ps[k].append(psnr(v, g))
        report['psnr'][clip] = {k: float(np.mean(v)) for k, v in ps.items()}
        print(clip, {k: round(float(np.mean(v)), 3) for k, v in ps.items()}, flush=True)
    a = {k: np.concatenate(v) for k, v in rows.items()}
    worse = a['err_s'] > a['err_r']
    out = {'worse_fraction': float(worse.mean())}
    for name in ('d', 'tex'):
        out[name] = {'spearman_err_s': float(spearmanr(a[name], a['err_s'])[0]),
                     'spearman_excess': float(spearmanr(a[name], a['err_s'] - a['err_r'])[0]),
                     'auroc_worse': auroc(a[name], worse),
                     'per_clip_auroc_worse': {cl: auroc(a[name][a['clip'] == cl], worse[a['clip'] == cl]) for cl in args.clips}}
    out['d']['spearman_flicker'] = float(spearmanr(a['d_t'], a['flick'])[0])
    out['tex']['spearman_flicker'] = float(spearmanr(a['tex'][len(a['tex']) - len(a['flick']):], a['flick'])[0]) if False else None
    # does d add information beyond texture? AUROC of d inside texture quintiles
    q = np.quantile(a['tex'], [0.2, 0.4, 0.6, 0.8])
    bins = np.digitize(a['tex'], q)
    out['d']['auroc_worse_within_texture_quintile'] = [auroc(a['d'][bins == b], worse[bins == b]) for b in range(5)]
    # gating oracle-free: replace the worst-d fraction of patches by the regression output
    for frac in (0.1, 0.25, 0.5):
        thr = np.quantile(a['d'], 1 - frac)
        mix = np.where(a['d'] > thr, a['err_r'], a['err_s'])
        rnd = np.where(np.random.default_rng(0).random(len(a['d'])) < frac, a['err_r'], a['err_s'])
        out[f'replace_top{int(frac * 100)}pct_by_d_mean_abs_err'] = {'by_d': float(mix.mean()), 'random': float(rnd.mean()),
                                                                    'none': float(a['err_s'].mean()), 'all_reg': float(a['err_r'].mean())}
    report['patch_stats'] = out
    print(json.dumps(out, indent=1))
    if args.out:
        args.out.write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
