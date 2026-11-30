"""Synthetic "phone ISP" LR clips with ground truth: exposure -> blur -> MATLAB bicubic x1/4 -> shot + read noise -> multi-frame
denoising -> H.264.

Motivation: the real phone clips (wild day/night) have far less residual high-frequency noise than any level of make_degraded_lr.py
(flat-region high-pass noise 0.6 / 1.4 against 3-9), because the phone already denoised them; the night clip is also darker. On the
night clip RDG flickered more than the per-frame Real-ESRGAN (EXPERIMENTS.md section 11). This degradation tries to reproduce that
regime with ground truth. ``gain`` < 1 darkens the scene (the ground truth is darkened the same way, see --gt-out).
"""
import argparse
import io
import zlib
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from fuse import down4
from make_degraded_lr import files_of

# gain, blur sigma (HR px), shot-noise factor, read-noise std, NLM strength, temporal window, H.264 CRF
LEVELS = {'phone_day': (1.0, 1.0, 0.25, 2.0, 7.0, 5, 24),
          'phone_night': (0.55, 1.0, 0.6, 3.0, 12.0, 5, 26)}


def degrade_phone(frames, level, rng):
    import av
    gain, blur, shot, read, h, win, crf = LEVELS[level]
    lrs = []
    for f in frames:
        x = down4(cv2.GaussianBlur(f.astype(np.float32) * gain, (0, 0), blur))
        std = np.sqrt(shot * np.clip(x, 0, 255) + read ** 2)
        lrs.append(np.clip(np.rint(x + rng.normal(0, 1, x.shape).astype(np.float32) * std), 0, 255).astype(np.uint8))
    den, n = [], len(lrs)
    for t in range(n):
        w = min(win, 2 * min(t, n - 1 - t) + 1)  # odd window that fits inside the clip
        den.append(cv2.fastNlMeansDenoisingColoredMulti(lrs[t - w // 2:t + w // 2 + 1], w // 2, w, None, h, h, 7, 21))
    buf = io.BytesIO()
    with av.open(buf, 'w', format='mp4') as c:
        s = c.add_stream('libx264', rate=24, options={'crf': str(crf), 'preset': 'medium'})
        s.height, s.width = den[0].shape[:2]
        s.pix_fmt, s.time_base = 'yuv420p', Fraction(1, 24)
        for f in den:
            c.mux(s.encode(av.VideoFrame.from_ndarray(f, format='bgr24')))
        c.mux(s.encode())
    buf.seek(0)
    with av.open(buf) as c:
        out = [f.to_ndarray(format='bgr24') for f in c.decode(video=0)]
    if len(out) != n or out[0].shape != den[0].shape:
        raise RuntimeError('codec changed the frame count or size')
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gt-root', type=Path, required=True)
    p.add_argument('--clips', nargs='+', required=True)
    p.add_argument('--level', choices=sorted(LEVELS), required=True)
    p.add_argument('--max-frames', type=int)
    p.add_argument('--out-root', type=Path, required=True)
    p.add_argument('--gt-out', type=Path, help='write the exposure-scaled ground truth here (needed when gain != 1)')
    args = p.parse_args()
    gain = LEVELS[args.level][0]
    for clip in args.clips:
        out = args.out_root / clip
        if out.exists() and any(out.iterdir()):
            raise FileExistsError(out)
        out.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(zlib.crc32(f'{clip}-{args.level}'.encode()))
        frames = [cv2.imread(str(f), cv2.IMREAD_COLOR) for f in files_of(args.gt_root / clip)[:args.max_frames]]
        for i, y in enumerate(degrade_phone(frames, args.level, rng)):
            cv2.imwrite(str(out / f'{i:08d}.png'), y)
        if args.gt_out:
            g = args.gt_out / clip
            g.mkdir(parents=True, exist_ok=True)
            for i, f in enumerate(frames):
                cv2.imwrite(str(g / f'{i:08d}.png'), np.clip(np.rint(f.astype(np.float32) * gain), 0, 255).astype(np.uint8))
        print(clip, len(frames), 'frames', args.level, flush=True)


if __name__ == '__main__':
    main()
