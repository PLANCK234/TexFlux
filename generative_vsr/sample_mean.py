"""Average K diffusion samples of the same input frame by frame (a Monte-Carlo estimate of the posterior mean).

Writes <out-root>/k<K>/<clip>/<frame>.png for K = 1..len(samples) (the first K samples, in the order given) and prints the luma
PSNR of each K against the ground truth together with the prediction of a calibrated sampler, err(K) = err(1) * (1 + 1/K) / 2
(i.e. error = posterior variance * (1 + 1/K), with err(1) = 2 * variance).
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def frames(folder):
    return sorted(f for f in Path(folder).iterdir() if f.suffix == '.png')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gt', type=Path, required=True)
    p.add_argument('--samples', type=Path, nargs='+', required=True)
    p.add_argument('--clips', nargs='+', default=['000', '011', '015'])
    p.add_argument('--crop', type=int, default=4)
    p.add_argument('--out-root', type=Path)
    p.add_argument('--json', type=Path)
    args = p.parse_args()
    K, c = len(args.samples), args.crop
    mse = np.zeros(K)
    count = 0
    for clip in args.clips:
        gt = frames(args.gt / clip)
        lists = [frames(s / clip) for s in args.samples]
        n = min(len(gt), *map(len, lists))
        for i in range(n):
            g = cv2.imread(str(gt[i])).astype(np.float64)
            acc = np.zeros_like(g)
            for k in range(K):
                acc += cv2.imread(str(lists[k][i])).astype(np.float64)
                m = np.clip(np.rint(acc / (k + 1)), 0, 255)
                mse[k] += np.mean((m[c:-c, c:-c] - g[c:-c, c:-c]) ** 2)
                if args.out_root:
                    o = args.out_root / f'k{k + 1}' / clip
                    o.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(o / f'{i + 1:06d}.png'), m.astype(np.uint8))
            count += 1
    mse /= count
    psnr = 10 * np.log10(255 ** 2 / mse)
    pred = 10 * np.log10(255 ** 2 / (mse[0] * (1 + 1 / np.arange(1, K + 1)) / 2))
    rows = [{'K': k + 1, 'psnr_rgb_of_mean_mse': float(psnr[k]), 'calibrated_prediction': float(pred[k])} for k in range(K)]
    for r in rows:
        print(f"K={r['K']}: {r['psnr_rgb_of_mean_mse']:.3f} dB (calibrated sampler would give {r['calibrated_prediction']:.3f})")
    print(f'K->inf for a calibrated sampler: {10 * np.log10(255 ** 2 / (mse[0] / 2)):.3f} dB')
    if args.json:
        args.json.write_text(json.dumps({'samples': [str(s) for s in args.samples], 'rows': rows}, indent=1) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
