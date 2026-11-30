"""Uncertainty-gated detail transfer: add the generative high frequencies only where independent samples agree.

    out = R + g * HP_sigma(S - R),    g = 1 / (1 + (u / tau)^2)

R: regression output (fine-tuned EDVR). S: one sample or the mean of K samples. u: an uncertainty map, either
  'disagree'  the per-pixel standard deviation of the K samples (luma, Gaussian-smoothed), or
  'texture'   the gradient magnitude of R, smoothed the same way (control: "errors are where texture is").
tau is a multiple of the median of u over all frames of the level, so nothing is fitted on the ground truth.
Configs (name=source,map,multiplier; multiplier 'inf' = no gating): see --config.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

SIGMA_MAP = 4.0


def frames(folder):
    return sorted(f for f in Path(folder).iterdir() if f.suffix == '.png')


def luma(img):
    return 0.114 * img[..., 0] + 0.587 * img[..., 1] + 0.299 * img[..., 2]


def maps(samples, reg):
    k = np.stack([luma(s) for s in samples])
    dis = cv2.GaussianBlur(k.std(0), (0, 0), SIGMA_MAP)
    gy, gx = np.gradient(cv2.GaussianBlur(luma(reg), (0, 0), 1.0))
    tex = cv2.GaussianBlur(np.hypot(gx, gy), (0, 0), SIGMA_MAP)
    return {'disagree': dis, 'texture': tex}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--reg', type=Path, required=True)
    p.add_argument('--samples', type=Path, nargs='+', required=True, help='K sample roots; the first one is the "single" source')
    p.add_argument('--clips', nargs='+', default=['000', '011', '015'])
    p.add_argument('--sigma', type=float, default=2.0)
    p.add_argument('--config', action='append', required=True, help='NAME=mean|single,disagree|texture,multiplier')
    p.add_argument('--out-root', type=Path, required=True)
    args = p.parse_args()
    cfg = {n: v.split(',') for n, v in (c.split('=', 1) for c in args.config)}
    load = lambda f: cv2.imread(str(f), cv2.IMREAD_COLOR).astype(np.float32)  # noqa: E731
    lists = {c: ([frames(args.reg / c)], [frames(s / c) for s in args.samples]) for c in args.clips}
    med = {}
    for kind in ('disagree', 'texture'):  # medians over the level, from a subsample of frames
        vals = []
        for c in args.clips:
            (rf,), sf = lists[c]
            for i in range(0, min(len(rf), *map(len, sf)), 8):
                vals.append(maps([load(s[i]) for s in sf], load(rf[i]))[kind][::8, ::8].ravel())
        med[kind] = float(np.median(np.concatenate(vals)))
    print('medians', med, flush=True)
    for c in args.clips:
        (rf,), sf = lists[c]
        for i in range(min(len(rf), *map(len, sf))):
            r = load(rf[i])
            ss = [load(s[i]) for s in sf]
            m = maps(ss, r)
            src = {'mean': np.mean(ss, 0), 'single': ss[0]}
            for name, (which, kind, mult) in cfg.items():
                d = src[which] - r
                hp = d - cv2.GaussianBlur(d, (0, 0), args.sigma)
                g = 1.0 if mult == 'inf' else 1.0 / (1.0 + (m[kind] / (float(mult) * med[kind])) ** 2)
                out = np.clip(np.rint(r + (g[..., None] if not np.isscalar(g) else g) * hp), 0, 255).astype(np.uint8)
                o = args.out_root / name / c
                o.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(o / f'{i + 1:06d}.png'), out)
        print(c, 'done', flush=True)


if __name__ == '__main__':
    main()
