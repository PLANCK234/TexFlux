"""LR frames for a 2x2 test of blur kernel x sampling phase (x4), without resampling any model output.

* kernel ``bicubic``: MATLAB-style antialiased cubic (a=-0.5, stretched x4); ``gauss``: Gaussian, sigma 1.5 (13 taps at phase 0).
* phase ``center``: LR pixel i is centred on HR position 4i+1.5 (MATLAB imresize, BI); ``topleft``: HR position 4i ([::4, ::4], BD).

(bicubic, center) is the REDS bicubic degradation and (gauss, topleft) is TecoGAN's, so those two act as self-checks (``--check``);
the other two cells separate "the blur is different" from "the sampling grid is shifted by 1.5 HR px".
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

EXTS = {'.png', '.jpg', '.jpeg'}


def cubic(x):
    x = np.abs(x)
    return np.where(x <= 1, 1.5 * x ** 3 - 2.5 * x ** 2 + 1, np.where(x < 2, -0.5 * x ** 3 + 2.5 * x ** 2 - 4 * x + 2, 0))


def sampling_matrix(n, kernel, phase):
    centres = 4 * np.arange(n // 4) + (1.5 if phase == 'center' else 0.0)
    radius = 8 if kernel == 'bicubic' else 6
    m = np.zeros((n // 4, n), np.float64)
    for i, c in enumerate(centres):
        j = np.arange(int(np.floor(c - radius)), int(np.ceil(c + radius)) + 1)
        w = cubic((j - c) / 4) if kernel == 'bicubic' else np.where(np.abs(j - c) <= 6.5, np.exp(-(j - c) ** 2 / (2 * 1.5 ** 2)), 0)
        w = w / w.sum()
        if kernel == 'bicubic':  # symmetric padding, as MATLAB
            k = np.where(j < 0, -j - 1, np.where(j >= n, 2 * n - 1 - j, j))
        else:                    # reflect-101, as cv2.GaussianBlur
            k = np.where(j < 0, -j, np.where(j >= n, 2 * n - 2 - j, j))
        np.add.at(m[i], k, w)
    return m


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gt-root', type=Path, required=True)
    p.add_argument('--clips', nargs='+', required=True)
    p.add_argument('--kernel', choices=['bicubic', 'gauss'], required=True)
    p.add_argument('--phase', choices=['center', 'topleft'], required=True)
    p.add_argument('--out-root', type=Path)
    p.add_argument('--check', type=Path, help='Compare with an existing LR root instead of writing')
    args = p.parse_args()
    if bool(args.out_root) == bool(args.check):
        p.error('Give exactly one of --out-root and --check')
    for clip in args.clips:
        files = sorted(f for f in (args.gt_root / clip).iterdir() if f.suffix.lower() in EXTS)
        if args.check:
            files = files[::25]
        else:
            out = args.out_root / clip
            if out.exists() and any(out.iterdir()):
                raise FileExistsError(out)
            out.mkdir(parents=True, exist_ok=True)
        mats, stats = None, []
        for f in files:
            im = cv2.imread(str(f), cv2.IMREAD_COLOR).astype(np.float64)
            if mats is None:
                mats = [sampling_matrix(s, args.kernel, args.phase) for s in im.shape[:2]]
            lr = np.stack([mats[0] @ im[..., c] @ mats[1].T for c in range(3)], -1)
            lr = np.clip(np.floor(lr + 0.5), 0, 255).astype(np.uint8)
            if args.check:
                ref = cv2.imread(str(args.check / clip / f.name)).astype(int)
                d = np.abs(ref - lr)
                stats.append((d.max(), (d == 0).mean()))
            else:
                cv2.imwrite(str(out / f.name), lr)
        print(clip, len(files), 'frames', f'max diff {max(s[0] for s in stats)}, identical {np.mean([s[1] for s in stats]):.5f}'
              if stats else 'written')


if __name__ == '__main__':
    main()
