"""Measure a global spatial offset between SR outputs and ground truth.

For each candidate shift (dy, dx) in HR pixels (sub-pixel allowed, bilinear
resampling of the SR frame), PSNR is computed on the RGB frames with a wide
border crop. A peak away from (0, 0) means the method places content at a
different sub-pixel position than the ground truth, e.g. a model trained on
``[::4, ::4]`` subsampling (TecoGAN/BD) applied to centred bicubic (BI) input.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

EXTS = {'.png', '.jpg', '.jpeg'}


def frames(folder):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in EXTS)


def shifted(img, dy, dx):
    m = np.float32([[1, 0, dx], [0, 1, dy]])  # output(x) = input(x - d): content moves by +d
    return cv2.warpAffine(img, m, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 10 * np.log10(255 ** 2 / mse)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sr', required=True)
    p.add_argument('--gt', required=True)
    p.add_argument('--stride', type=int, default=10, help='Use every N-th frame')
    p.add_argument('--shifts', default='-2,-1.5,-1,-0.5,0,0.5,1,1.5,2')
    p.add_argument('--crop', type=int, default=16)
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    values = [float(v) for v in args.shifts.split(',')]
    sr_files, gt_files = frames(args.sr), frames(args.gt)
    if len(sr_files) != len(gt_files):
        raise ValueError('Frame count mismatch')
    pairs = [(cv2.imread(str(s)), cv2.imread(str(g))) for s, g in list(zip(sr_files, gt_files))[::args.stride]]
    c = args.crop
    grid = {}
    for dy in values:
        for dx in values:
            grid[f'{dy:+.1f},{dx:+.1f}'] = float(np.mean([psnr(shifted(s, dy, dx)[c:-c, c:-c], g[c:-c, c:-c])
                                                          for s, g in pairs]))
    best = max(grid, key=grid.get)
    report = {'sr': args.sr, 'frames_used': len(pairs), 'psnr_at_zero': grid['+0.0,+0.0'], 'best_shift_dy_dx': best,
              'psnr_at_best': grid[best], 'grid': grid}
    print(json.dumps({k: v for k, v in report.items() if k != 'grid'}, indent=1))
    if args.out:
        args.out.write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
