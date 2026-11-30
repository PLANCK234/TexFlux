"""Make "BD" low-resolution frames (Gaussian blur + subsampling), TecoGAN's training degradation.

Follows the HR->LR path of TecoGAN's lib/dataloader.py exactly:
``cv.GaussianBlur(im, (0,0), sigmaX=1.5)`` on the float image, then ``im[::4, ::4]``.
The result is rounded to uint8 PNG so the rest of the pipeline is unchanged
(quantisation error <= 0.5/255). Note that ``[::4, ::4]`` keeps the top-left
pixel of each 4x4 block, a 1.5 HR-pixel offset from the centred MATLAB-bicubic
(BI) degradation of REDS/Vimeo; models trained on BI therefore also see a shift.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

EXTS = {'.png', '.jpg', '.jpeg'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gt-root', type=Path, required=True)
    p.add_argument('--clips', nargs='+', required=True)
    p.add_argument('--out-root', type=Path, required=True)
    p.add_argument('--sigma', type=float, default=1.5)
    args = p.parse_args()
    for clip in args.clips:
        out = args.out_root / clip
        if out.exists() and any(out.iterdir()):
            raise FileExistsError(out)
        out.mkdir(parents=True, exist_ok=True)
        files = sorted(f for f in (args.gt_root / clip).iterdir() if f.suffix.lower() in EXTS)
        for f in files:
            im = cv2.imread(str(f), cv2.IMREAD_COLOR).astype(np.float32)
            lr = cv2.GaussianBlur(im, (0, 0), sigmaX=args.sigma)[::4, ::4]
            cv2.imwrite(str(out / f.name), np.clip(np.round(lr), 0, 255).astype(np.uint8))
        print(clip, len(files), 'frames', lr.shape)


if __name__ == '__main__':
    main()
