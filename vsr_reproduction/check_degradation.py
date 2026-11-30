"""Check which downsampling produced the provided LR frames.

EDVR's official models were trained on MATLAB ``imresize(..., 1/4, 'bicubic')``
(BI degradation). For each (LR, GT) pair this script downsamples GT with a
MATLAB-compatible bicubic and with OpenCV alternatives, and reports how close
each candidate is to the provided LR frame.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from metrics import matlab_imresize


def compare(candidate, lr):
    diff = np.abs(candidate.astype(int) - lr.astype(int))
    mse = float(np.mean(diff.astype(np.float64) ** 2))
    return {'psnr_db': None if mse == 0 else 10 * np.log10(255 ** 2 / mse),
            'max_abs_diff': int(diff.max()), 'fraction_identical': float(np.mean(diff == 0))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pair', nargs=2, action='append', metavar=('LR_PNG', 'GT_PNG'), required=True)
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    rows = []
    for lr_path, gt_path in args.pair:
        lr, gt = cv2.imread(lr_path, cv2.IMREAD_COLOR), cv2.imread(gt_path, cv2.IMREAD_COLOR)
        if lr is None or gt is None:
            raise ValueError(f'Cannot read {lr_path} or {gt_path}')
        if gt.shape[0] != 4 * lr.shape[0] or gt.shape[1] != 4 * lr.shape[1]:
            raise ValueError(f'GT is not exactly 4x LR: {gt.shape} vs {lr.shape}')
        size = (lr.shape[1], lr.shape[0])
        candidates = {
            'matlab_bicubic_uint8_passes': matlab_imresize(gt, 0.25, True),
            'matlab_bicubic_float_passes': matlab_imresize(gt, 0.25, False),
            'opencv_inter_cubic': cv2.resize(gt, size, interpolation=cv2.INTER_CUBIC),
            'opencv_inter_area': cv2.resize(gt, size, interpolation=cv2.INTER_AREA),
        }
        rows.append({'lr': lr_path, 'gt': gt_path,
                     'candidates': {name: compare(img, lr) for name, img in candidates.items()}})
    text = json.dumps(rows, indent=2)
    if args.out:
        args.out.write_text(text + '\n', encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
