"""Flow-guided recursive temporal filter for whole frames (RDG-S candidate: stabilise the restorer output before re-sampling).

out_0 = x_0;  out_t = (1 - m) * x_t + m * warp(out_{t-1}),  m = a outside the forward-backward occlusion mask, 0 inside.
Flow is DIS on the input frames x (same estimator and occlusion test as fuse.py). Unlike fuse.fused(temporal=...), which only
propagates the high band of the detail source, this filters every band, so it also damps low-frequency flicker of the restorer.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from fuse import flow, occlusion_mask, warp


def stabilized(frames, a):
    prev = None
    for t, x in enumerate(frames):
        y = x.astype(np.float32)
        if prev is not None and a > 0:
            bw, fw = flow(x, frames[t - 1]), flow(frames[t - 1], x)
            m = (~occlusion_mask(bw, fw)).astype(np.float32)[..., None] * a
            y = (1 - m) * y + m * warp(prev, bw)
        prev = y
        yield np.clip(np.rint(y), 0, 255).astype(np.uint8)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--in-root', type=Path, required=True)
    p.add_argument('--clips', nargs='+', required=True)
    p.add_argument('--a', type=float, required=True)
    p.add_argument('--out-root', type=Path, required=True)
    args = p.parse_args()
    from make_degraded_lr import files_of
    for clip in args.clips:
        out = args.out_root / clip
        out.mkdir(parents=True, exist_ok=False)
        frames = [cv2.imread(str(f), cv2.IMREAD_COLOR) for f in files_of(args.in_root / clip)]
        for i, y in enumerate(stabilized(frames, args.a), 1):
            cv2.imwrite(str(out / f'{i:06d}.png'), y)
        print(clip, i, 'frames', flush=True)


if __name__ == '__main__':
    main()
