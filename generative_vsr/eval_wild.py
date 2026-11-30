"""No-reference checks on real LR clips: sharpness, warping error under the input's own motion, and LR consistency.

LR consistency = PSNR between the MATLAB-bicubic x1/4 reduction of the output and the actual input. It needs no ground truth and
drops when a method changes observed content (it assumes bicubic reduction, so only compare methods, not absolute values).
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'vsr_reproduction'))
from analyze_edvr import warp  # noqa: E402
from benchmark import read_dir  # noqa: E402
from wild_nogt import input_motion, sharpness, upscale  # noqa: E402

from fuse import down4, fused  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lr-root', type=Path, required=True)
    p.add_argument('--clips', nargs='+', required=True)
    p.add_argument('--method', action='append', required=True, help='NAME=root (root/<clip>/*.png); bicubic is added')
    p.add_argument('--fuse', action='append', default=[], help='NAME=STRUCT,DETAIL,sigma[,gain[,temporal]]')
    p.add_argument('--crop', type=int, default=4)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    roots = dict(m.split('=', 1) for m in args.method)
    c, report = args.crop, {}
    for clip in args.clips:
        lr = read_dir(args.lr_root / clip)
        motion = input_motion(lr)
        seqs = {'bicubic': [cv2.resize(f, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC) for f in lr]}
        seqs.update({n: read_dir(Path(r) / clip) for n, r in roots.items()})
        for item in args.fuse:
            name, spec = item.split('=', 1)
            a, b, *num = spec.split(',')
            seqs[name] = list(fused(seqs[a], seqs[b], *map(float, num)))
        for name, sr in seqs.items():
            if len(sr) != len(lr):
                raise ValueError(f'{name} {clip}: {len(sr)} vs {len(lr)}')
            sharp, errs, cons = [], [], []
            for t, f in enumerate(sr):
                sharp.append(sharpness(f[c:-c, c:-c]))
                d = np.clip(down4(f.astype(np.float32)), 0, 255) - lr[t]
                cons.append(10 * np.log10(255 ** 2 / max(np.mean(d[2:-2, 2:-2] ** 2), 1e-9)))
                if t:
                    fl, valid = upscale(*motion[t], f.shape)
                    e = np.abs(f.astype(np.float32) - warp(sr[t - 1], fl).astype(np.float32)).mean(-1)
                    errs.append(float(e[c:-c, c:-c][valid[c:-c, c:-c]].mean()))
            report.setdefault(clip, {})[name] = {'sharpness': float(np.mean(sharp)), 'warp_error': float(np.mean(errs)),
                                                 'lr_consistency_psnr': float(np.mean(cons))}
            print(clip, f'{name:14s}', {k: round(v, 3) for k, v in report[clip][name].items()}, flush=True)
    args.out.write_text(json.dumps(report, indent=1) + '\n')


if __name__ == '__main__':
    main()
