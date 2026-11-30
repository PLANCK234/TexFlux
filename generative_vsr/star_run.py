"""STAR inference on folders of LR frames; writes PNG frames (and timing JSON) per clip.

Conditioning variants (official: bilinear x4 of the LR as both ControlNet hint and sampling start):
  --hint-root / --init-root: folders <root>/<clip>/*.png already at HR size (e.g. EDVR outputs) used instead.
``--hint-sub`` is appended after the clip name (benchmark.py stores <root>/<clip>/<method>/).
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import torch
import torch.nn.functional as F

from star_lib import Star, bgr_to_video, read_dir, video_to_bgr


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lr-root', type=Path, required=True)
    p.add_argument('--clips', nargs='+', required=True)
    p.add_argument('--out-root', type=Path, required=True)
    p.add_argument('--weights', required=True)
    p.add_argument('--vae-dir', required=True)
    p.add_argument('--embeds', required=True)
    p.add_argument('--hint-root', type=Path)
    p.add_argument('--init-root', type=Path)
    p.add_argument('--hint-sub', default='', help='Sub-folder below <root>/<clip> for both roots')
    p.add_argument('--prompt', default='positive')
    p.add_argument('--noise-levels', type=int, default=900)
    p.add_argument('--steps', type=int, default=15)
    p.add_argument('--solver-mode', choices=['fast', 'normal'], default='fast')
    p.add_argument('--cfg', type=float, default=7.5)
    p.add_argument('--chunk', type=int, default=32)
    p.add_argument('--max-frames', type=int)
    p.add_argument('--seed', type=int, default=666, help='Sampling seed (666 is the official one)')
    p.add_argument('--lora', help='LoRA checkpoint from train_lora.py')
    p.add_argument('--lora-scale', type=float, default=1.0)
    p.add_argument('--no-color-fix', action='store_true')
    args = p.parse_args()
    star = Star(args.weights, args.vae_dir, args.embeds)
    if args.lora:
        from lora import load_lora
        load_lora(star.unet, args.lora, args.lora_scale)
    for clip in args.clips:
        out = args.out_root / clip
        if (out / 'run.json').exists():
            print(clip, 'already done', flush=True)
            continue
        out.mkdir(parents=True, exist_ok=True)
        lr = bgr_to_video(read_dir(args.lr_root / clip)[:args.max_frames])
        size = (lr.shape[2] * 4, lr.shape[3] * 4)

        def hr(root):
            if root is None:
                return F.interpolate(lr, size, mode='bilinear')
            v = bgr_to_video(read_dir(root / clip / args.hint_sub)[:args.max_frames])
            if tuple(v.shape[2:]) != size or len(v) != len(lr):
                raise ValueError(f'{root}/{clip}: {tuple(v.shape)} vs {size}')
            return v
        hint = hr(args.hint_root)
        init = hr(args.init_root) if args.init_root != args.hint_root else None
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        sr = star.enhance(hint, None if args.no_color_fix else lr, init, args.prompt, args.noise_levels, args.steps,
                          args.solver_mode, args.cfg, args.chunk, seed=args.seed)
        seconds = time.time() - t0
        for i, frame in enumerate(video_to_bgr(sr)):
            if not cv2.imwrite(str(out / f'{i + 1:06d}.png'), frame):
                raise OSError('Failed to write frame')
        info = {'clip': clip, 'frames': len(lr), 'seconds': seconds, 'seconds_per_frame': seconds / len(lr),
                'peak_gb': torch.cuda.max_memory_allocated() / 2 ** 30,
                'args': {k: str(v) for k, v in vars(args).items()}}
        (out / 'run.json').write_text(json.dumps(info, indent=1) + '\n')
        print(clip, f'{seconds:.0f}s, {seconds / len(lr):.2f} s/frame, peak {info["peak_gb"]:.1f} GB', flush=True)


if __name__ == '__main__':
    main()
