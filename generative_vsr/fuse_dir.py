"""Write fuse.fused frames to disk (RDG-C-T / RDG-CV-T frames, the input of stabilize.py).

Same call as eval_frames.py --fuse NAME=STRUCT,DETAIL,sigma,gain,temporal, but saves every frame as <out-root>/<clip>/%06d.png.
"""
import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'vsr_reproduction'))
from benchmark import read_dir  # noqa: E402

from fuse import fused  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--struct-root', type=Path, required=True, help='restorer output (low band), e.g. ftedvrv')
    p.add_argument('--detail-root', type=Path, required=True, help='generator output (high band), e.g. rdgcv')
    p.add_argument('--sigma', type=float, default=4)
    p.add_argument('--gain', type=float, default=1.25)
    p.add_argument('--temporal', type=float, default=0.5)
    p.add_argument('--clips', nargs='+', required=True)
    p.add_argument('--out-root', type=Path, required=True)
    args = p.parse_args()
    for clip in args.clips:
        out = args.out_root / clip
        out.mkdir(parents=True, exist_ok=False)
        frames = fused(read_dir(args.struct_root / clip), read_dir(args.detail_root / clip), args.sigma, args.gain, args.temporal)
        for i, f in enumerate(frames, 1):
            cv2.imwrite(str(out / f'{i:06d}.png'), f)
        print(clip, i, 'frames', flush=True)


if __name__ == '__main__':
    main()
