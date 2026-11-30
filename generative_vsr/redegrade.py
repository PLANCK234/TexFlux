"""Restore -> re-sample -> generate (RDG), step 2: turn restored HR frames back into a clean LR input for a per-frame generator.

A per-frame GAN sees each noisy, compressed LR frame on its own, so its hallucinated detail follows the per-frame noise (flicker) and
its quality falls with the degradation. RDG first restores the clip with a multi-frame regression model (fine-tuned EDVR), then
re-samples that restoration to the LR grid with the mildest corner of the generator's own training degradations, and only then runs
the generator. The re-sampling is fixed in advance (not tuned): Gaussian blur 0.1 HR px -> MATLAB bicubic x1/4 -> no noise -> JPEG 95,
i.e. the (blur, noise, quality) = (0.1, 0, 95) corner of the range used to fine-tune the generators (0.1-2.5, 0-10, 40-95).
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from make_degraded_lr import degrade, files_of

CORNER = (0.1, 0.0, 95)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--hr-root', type=Path, required=True, help='restored HR frames, <root>/<clip>/*.png')
    p.add_argument('--clips', nargs='+', required=True)
    p.add_argument('--out-root', type=Path, required=True)
    args = p.parse_args()
    rng = np.random.default_rng(0)  # unused: the noise level is 0
    for clip in args.clips:
        out = args.out_root / clip
        out.mkdir(parents=True, exist_ok=True)
        for i, f in enumerate(files_of(args.hr_root / clip)):
            img = cv2.imread(str(f), cv2.IMREAD_COLOR)
            cv2.imwrite(str(out / f'{i + 1:06d}.png'), degrade(img, CORNER, rng))
        print(clip, 'done', flush=True)


if __name__ == '__main__':
    main()
