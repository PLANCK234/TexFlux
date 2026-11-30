"""Per-clip motion magnitude of Vimeo90K-T, to relate EDVR's gain to motion.

For every septuplet, OpenCV DIS optical flow is computed on the LR frames from
the centre frame im4 to im3/im5 (adjacent) and to im1/im7 (+-3 frames); the
mean flow magnitude (LR pixels) is stored in the order of the clip list. The
LR frames are tiny (112x64), so this is a coarse motion proxy, not ground truth.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error(f'{args.out} exists')
    clips = [c.strip() for c in (args.root / 'sep_testlist.txt').read_text().splitlines() if c.strip()]
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    adjacent, far = [], []
    for n, clip in enumerate(clips, 1):
        gray = {i: cv2.imread(str(args.root / 'low_resolution' / clip / f'im{i}.png'), cv2.IMREAD_GRAYSCALE)
                for i in (1, 3, 4, 5, 7)}
        mag = lambda j: float(np.linalg.norm(dis.calc(gray[4], gray[j], None), axis=-1).mean())  # noqa: E731
        adjacent.append((mag(3) + mag(5)) / 2)
        far.append((mag(1) + mag(7)) / 2)
        if n % 1000 == 0:
            print(n, flush=True)
    args.out.write_text(json.dumps({'clips': clips, 'flow': 'DIS medium on LR grayscale, from im4',
                                    'mean_mag_adjacent_lr_px': adjacent, 'mean_mag_pm3_lr_px': far}) + '\n',
                        encoding='utf-8')


if __name__ == '__main__':
    main()
