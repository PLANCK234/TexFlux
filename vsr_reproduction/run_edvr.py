"""Run the official pretrained EDVR-L x4 on one clip (video file or frame directory).

Mirrors baselines/run.py: lossless PNG frames, metrics.json, optional preview.mp4.
With --gt, PSNR/SSIM are reported under both the baselines protocol (RGB,
skimage SSIM, --crop) and the BasicSR/EDVR-paper protocol (Gaussian SSIM,
crop 0, RGB and Y). See README.md.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'baselines'))
from run import frames  # noqa: E402  (same reader as baselines/)

from edvr_arch import edvr_sequence, load_edvr  # noqa: E402
from metrics import GPUMetrics, null_inf  # noqa: E402


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', required=True, help='LR video file or lexically sorted frame directory')
    p.add_argument('--output', required=True, help='New or empty output directory')
    p.add_argument('--checkpoint', required=True, help='Official BasicSR-format EDVR checkpoint (.pth)')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--padding', default='reflection_circle',
                   choices=['reflection_circle', 'reflection', 'replicate', 'circle'],
                   help='How missing neighbours at clip ends are filled (BasicSR test default: reflection_circle)')
    p.add_argument('--tile', type=int, default=0, help='LR tile size for large inputs; 0 = whole frame')
    p.add_argument('--gt', help='Aligned HR video or frame directory for PSNR/SSIM')
    p.add_argument('--crop', type=int, default=4, help='HR pixels cropped per edge for the baselines protocol')
    p.add_argument('--fps', type=float, help='Write preview.mp4 at this frame rate (no audio)')
    args = p.parse_args()
    if args.crop < 0 or args.tile < 0 or (args.fps is not None and args.fps <= 0):
        p.error('crop and tile must be nonnegative; fps must be positive')
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise ValueError('Output directory must be new or empty; refusing to overwrite results')
    output.mkdir(parents=True, exist_ok=True)

    lr = list(frames(args.input))
    if not lr:
        raise ValueError('Input contains no readable frames')
    if any(f.shape != lr[0].shape for f in lr):
        raise ValueError('All input frames must have the same size')
    model, config = load_edvr(args.checkpoint, args.device)
    gt = iter(frames(args.gt)) if args.gt else None
    metric = GPUMetrics(args.device) if gt is not None else None

    rows, writer, infer_seconds = [], None, 0.0
    start = time.perf_counter()
    sr_iter = edvr_sequence(model, lr, args.device, args.padding, tile=args.tile)
    try:
        for index in range(1, len(lr) + 1):
            t0 = time.perf_counter()
            image = next(sr_iter)  # includes GPU->CPU copy, which synchronises
            infer_seconds += time.perf_counter() - t0
            if gt is not None:
                reference = next(gt, None)
                if reference is None or reference.shape != image.shape:
                    raise ValueError(f'Ground truth missing or dimensions mismatch at frame {index}')
                p1 = metric.part1(image, reference, args.crop)
                rgb = metric.basicsr(image, reference, 0, y=False)
                y = metric.basicsr(image, reference, 0, y=True)
                rows.append({'frame': index, 'part1_psnr_db': null_inf(p1[0]), 'part1_ssim': p1[1],
                             'basicsr_rgb_psnr_db': null_inf(rgb[0]), 'basicsr_rgb_ssim': rgb[1],
                             'basicsr_y_psnr_db': null_inf(y[0]), 'basicsr_y_ssim': y[1]})
            if not cv2.imwrite(str(output / f'{index:06d}.png'), image):
                raise OSError('Failed to write output frame')
            if args.fps:
                if writer is None:
                    writer = cv2.VideoWriter(str(output / 'preview.mp4'), cv2.VideoWriter_fourcc(*'mp4v'),
                                             args.fps, (image.shape[1], image.shape[0]))
                    if not writer.isOpened():
                        raise OSError('Unable to open MP4 writer')
                writer.write(image)
        if gt is not None and next(gt, None) is not None:
            raise ValueError('Ground truth has more frames than input')
    finally:
        if writer is not None:
            writer.release()
    elapsed = time.perf_counter() - start
    summary = {
        'method': 'edvr', 'checkpoint': str(args.checkpoint), 'config': config, 'scale': 4,
        'frames': len(lr), 'padding': args.padding, 'tile': args.tile, 'device': args.device,
        'elapsed_seconds': elapsed, 'inference_seconds_including_transfer': infer_seconds,
        'part1_crop_pixels': args.crop,
        'means': {key: mean([r[key] for r in rows]) for key in rows[0] if key != 'frame'} if rows else None,
        'per_frame': rows,
    }
    (output / 'metrics.json').write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({k: v for k, v in summary.items() if k != 'per_frame'}, indent=2))


if __name__ == '__main__':
    main()
