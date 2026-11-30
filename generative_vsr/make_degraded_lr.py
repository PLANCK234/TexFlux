"""Synthetic "real-world" LR clips with ground truth: blur (HR) -> MATLAB bicubic x1/4 -> Gaussian noise -> JPEG.

The sampling grid is the centred grid of the REDS bicubic LR, so EDVR/STAR/EDSR stay comparable to the clean bicubic runs. Degradation levels are
fixed here, before any result was looked at. Noise is independent per frame and colour channel (fixed seed per clip); JPEG is per
frame (no inter-frame codec), so this is only a model of real degradations. ``--denoise`` writes a non-local-means denoised copy
instead, used as the fair "denoise then super-resolve" control.
Level ``unseen`` uses other operators than the LoRA training range: linear motion blur, spatially correlated signal-dependent noise
and an H.264 inter-frame codec (needs PyAV). It was also fixed before any result on it was looked at.
"""
import argparse
import zlib
from pathlib import Path

import cv2
import numpy as np

from fuse import down4

EXTS = {'.png', '.jpg', '.jpeg'}
LEVELS = {'mild': (0.8, 3.0, 75), 'hard': (2.0, 8.0, 50)}  # blur sigma (HR px), noise sigma (0-255), JPEG quality


def files_of(folder):
    return sorted(f for f in folder.iterdir() if f.suffix.lower() in EXTS)


def degrade(img, level, rng):
    """level: name in LEVELS or a (blur, noise, JPEG quality) tuple."""
    blur, noise, quality = LEVELS[level] if isinstance(level, str) else level
    x = cv2.GaussianBlur(img.astype(np.float32), (0, 0), blur)
    x = down4(x) + rng.normal(0, noise, (img.shape[0] // 4, img.shape[1] // 4, 3)).astype(np.float32)
    x = np.clip(np.rint(x), 0, 255).astype(np.uint8)
    ok, code = cv2.imencode('.jpg', x, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise OSError('JPEG encoding failed')
    return cv2.imdecode(code, cv2.IMREAD_COLOR)


UNSEEN = {'motion_px': 9, 'noise_std': 4.0, 'noise_corr_px': 0.8, 'crf': 30}


def degrade_unseen(frames, rng):
    """Motion blur (HR, one angle per clip) -> bicubic x1/4 -> correlated noise with std ~ sqrt(intensity) -> H.264 (yuv420p, CRF)."""
    import io
    from fractions import Fraction

    import av
    n = UNSEEN['motion_px']
    angle, k = rng.uniform(0, np.pi), np.zeros((n, n), np.float32)
    for t in np.linspace(-(n // 2), n // 2, 8 * n):
        k[int(round(n // 2 + t * np.sin(angle))), int(round(n // 2 + t * np.cos(angle)))] += 1
    k /= k.sum()
    lrs = []
    for f in frames:
        x = down4(cv2.filter2D(f.astype(np.float32), -1, k))
        e = cv2.GaussianBlur(rng.normal(0, 1, x.shape).astype(np.float32), (0, 0), UNSEEN['noise_corr_px'])
        e *= UNSEEN['noise_std'] / e.std() * np.sqrt(np.clip(x, 0, 255) / 128)
        lrs.append(np.clip(np.rint(x + e), 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    with av.open(buf, 'w', format='mp4') as c:
        s = c.add_stream('libx264', rate=24, options={'crf': str(UNSEEN['crf']), 'preset': 'medium'})
        s.height, s.width = lrs[0].shape[:2]
        s.pix_fmt, s.time_base = 'yuv420p', Fraction(1, 24)
        for f in lrs:
            c.mux(s.encode(av.VideoFrame.from_ndarray(f, format='bgr24')))
        c.mux(s.encode())
    buf.seek(0)
    with av.open(buf) as c:
        out = [f.to_ndarray(format='bgr24') for f in c.decode(video=0)]
    if len(out) != len(frames) or out[0].shape != lrs[0].shape:
        raise RuntimeError('codec changed the frame count or size')
    return out, buf.getbuffer().nbytes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gt-root', type=Path, help='HR clips (degradation mode)')
    p.add_argument('--lr-root', type=Path, help='LR clips (denoise mode)')
    p.add_argument('--clips', nargs='+', required=True)
    p.add_argument('--level', choices=sorted(LEVELS) + ['unseen'])
    p.add_argument('--denoise', type=float, help='NLM strength h applied to --lr-root')
    p.add_argument('--max-frames', type=int)
    p.add_argument('--out-root', type=Path, required=True)
    args = p.parse_args()
    if (args.denoise is None) == (args.level is None):
        p.error('Give exactly one of --level (with --gt-root) and --denoise (with --lr-root)')
    for clip in args.clips:
        out = args.out_root / clip
        if out.exists() and any(out.iterdir()):
            raise FileExistsError(out)
        out.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(zlib.crc32(f'{clip}-{args.level}'.encode()))
        root = args.gt_root if args.level else args.lr_root
        if args.level == 'unseen':
            frames, size = degrade_unseen([cv2.imread(str(f), cv2.IMREAD_COLOR) for f in files_of(root / clip)[:args.max_frames]], rng)
            for i, y in enumerate(frames):
                cv2.imwrite(str(out / f'{i:08d}.png'), y)
            print(clip, len(frames), f'frames unseen, {size * 8 * 24 / len(frames) / 1000:.0f} kbit/s', flush=True)
            continue
        for i, f in enumerate(files_of(root / clip)[:args.max_frames]):
            img = cv2.imread(str(f), cv2.IMREAD_COLOR)
            y = degrade(img, args.level, rng) if args.level else cv2.fastNlMeansDenoisingColored(img, None, args.denoise, args.denoise, 7, 21)
            cv2.imwrite(str(out / f'{i:08d}.png'), y)
        print(clip, i + 1, 'frames', args.level or f'denoise h={args.denoise}', flush=True)


if __name__ == '__main__':
    main()
