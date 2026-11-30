"""Run many propagation configurations on the same input frames, computing flow once per clip.

usage: sweep.py --in-root R --clips c1 c2 --out-prefix P --configs NAME:a,interp,scheme,limiter,cap ...
writes P<NAME>/<clip>/%06d.png; an existing output clip dir is skipped (resumable).
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'eptp'))
from eptp import flow, propagate  # noqa: E402


def parse(c):
    name, v = c.split(':')
    a, interp, scheme, lim, cap = v.split(',')
    return name, dict(a=float(a), interp=interp, scheme=scheme, limiter=lim == '1', cap=float(cap))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--in-root', type=Path, required=True)
    p.add_argument('--clips', nargs='+', required=True)
    p.add_argument('--out-prefix', required=True)
    p.add_argument('--configs', nargs='+', required=True)
    args = p.parse_args()
    confs = [parse(c) for c in args.configs]
    for clip in args.clips:
        todo = [(n, k) for n, k in confs if not (Path(f'{args.out_prefix}{n}') / clip).is_dir()]
        if not todo:
            continue
        files = sorted(f for f in (args.in_root / clip).iterdir() if f.suffix == '.png')
        frames = [cv2.imread(str(f), cv2.IMREAD_COLOR) for f in files]
        flows = [None] + [(flow(frames[t], frames[t - 1]), flow(frames[t - 1], frames[t])) for t in range(1, len(frames))]
        for n, k in todo:
            out = Path(f'{args.out_prefix}{n}') / clip
            tmp = out.with_name(out.name + '.tmp')
            tmp.mkdir(parents=True, exist_ok=True)
            for i, y in enumerate(propagate(frames, flows=flows, **k), 1):
                cv2.imwrite(str(tmp / f'{i:06d}.png'), np.clip(np.rint(y), 0, 255).astype(np.uint8))
            tmp.rename(out)
        print(clip, len(frames), 'frames', len(todo), 'configs', flush=True)


if __name__ == '__main__':
    main()
