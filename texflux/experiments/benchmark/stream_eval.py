"""Streaming evaluation for scaling: propagate every configuration in memory and score it, no frames written.

Same metrics and protocol as generative_vsr/eval_frames.py (GPUMetrics, Perceptual/LPIPS, TemporalExtra warp error with GT flow,
crop 4); outputs are rounded to uint8 exactly as a saved PNG would be, so numbers match eval_frames on saved frames.
Adds per-frame texture truthfulness (Ec, Eh, rho at sigma 1.5 and 4; see experiments/texture/texture_truth.py).
Flow for propagation is computed once per clip and shared by all configurations.
usage: stream_eval.py --gt-root GT --in-root INPUT --clips ... --configs NAME:a,interp,scheme,limiter,cap ... --out OUT.json
       [--keep-input]   also score the unpropagated input as method 'in'
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'eptp')); sys.path.insert(0, str(R.parent / 'generative_vsr')); sys.path.insert(0, str(R.parent / 'vsr_reproduction'))
from eptp import flow, propagate  # noqa: E402
from benchmark import FRAME_KEYS, Perceptual, TemporalExtra, mean, read_dir  # noqa: E402
from metrics import GPUMetrics, null_inf  # noqa: E402
from sweep import parse  # noqa: E402

SIGMAS = (1.5, 4.0)


def texture(sr, gt, crop=4):
    out = {}
    x, y = sr.astype(np.float32)[crop:-crop, crop:-crop], gt.astype(np.float32)[crop:-crop, crop:-crop]
    for s in SIGMAS:
        h, t = x - cv2.GaussianBlur(x, (0, 0), s), y - cv2.GaussianBlur(y, (0, 0), s)
        ht, tt, hh = float((h * t).sum()), float((t * t).sum()), float((h * h).sum())
        out[f'Ec{s}'] = ht * ht / tt / tt; out[f'Eh{s}'] = (hh - ht * ht / tt) / tt; out[f'rho{s}'] = ht / np.sqrt(hh * tt + 1e-12)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--gt-root', type=Path, required=True); p.add_argument('--in-root', type=Path, required=True)
    p.add_argument('--clips', nargs='+', required=True); p.add_argument('--configs', nargs='+', required=True)
    p.add_argument('--keep-input', action='store_true'); p.add_argument('--crop', type=int, default=4)
    p.add_argument('--out', type=Path, required=True); p.add_argument('--device', default='cuda')
    args = p.parse_args()
    if args.out.exists():
        p.error(f'{args.out} exists')
    confs = [parse(c) for c in args.configs]
    names = (['in'] if args.keep_input else []) + [n for n, _ in confs]
    metric, perceptual, extra = GPUMetrics(args.device), Perceptual(args.device, args.crop, []), TemporalExtra(args.crop)
    tex_keys = [f'{k}{s}' for s in SIGMAS for k in ('Ec', 'Eh', 'rho')]
    results = {n: {'per_clip': {}} for n in names}
    t0 = time.time()
    for clip in args.clips:
        gt = read_dir(args.gt_root / clip); x = read_dir(args.in_root / clip)
        assert len(gt) == len(x), clip
        gt_gpu = [torch.from_numpy(g).to(args.device) for g in gt]
        gt_bytes = [perceptual.byte(g) for g in gt_gpu]
        gt_change = [None] + [perceptual.distance(perceptual.to_float(gt_bytes[i - 1]), perceptual.to_float(gt_bytes[i]))
                              for i in range(1, len(gt))]
        gt_flows = [None] + [extra.gt_pair(gt[i - 1], gt[i]) for i in range(1, len(gt))]
        flows = [None] + [(flow(x[t], x[t - 1]), flow(x[t - 1], x[t])) for t in range(1, len(x))]
        for name in names:
            gen = iter(x) if name == 'in' else (np.clip(np.rint(y), 0, 255).astype(np.uint8)
                                                for y in propagate(x, flows=flows, **dict(confs)[name]))
            rows = {k: [] for k in list(FRAME_KEYS) + tex_keys}
            prev, prev_np = None, None
            for i, sr in enumerate(gen):
                sr_gpu = torch.from_numpy(sr).to(args.device)
                sc = metric.all_protocols(sr_gpu, gt_gpu[i], args.crop)
                for pre in ('part1', 'basicsr_rgb', 'basicsr_y'):
                    rows[f'{pre}_psnr_db'].append(null_inf(sc[pre][0])); rows[f'{pre}_ssim'].append(sc[pre][1])
                cur = perceptual.to_float(perceptual.byte(sr_gpu))
                rows['lpips'].append(perceptual.distance(perceptual.to_float(gt_bytes[i]), cur))
                if prev is not None:
                    signed = (perceptual.distance(prev, cur) - gt_change[i]) * 100
                    rows['tlp100'].append(abs(signed)); rows['tlp100_signed'].append(signed)
                    tof, err = extra.scores(prev_np, sr, gt_flows[i]); rows['tof'].append(tof); rows['warp_error'].append(err)
                for k, v in texture(sr, gt[i], args.crop).items():
                    rows[k].append(v)
                prev, prev_np = cur, sr
            summ = {k: mean(v) for k, v in rows.items()}; summ['frames'] = len(gt)
            results[name]['per_clip'][clip] = summ
        print(f'[{time.time() - t0:6.0f}s] {clip} {len(gt)} frames {len(names)} methods', flush=True)
    for n in names:
        cl = results[n]['per_clip']
        results[n]['mean_over_clips'] = {k: mean([c[k] for c in cl.values()]) for k in list(FRAME_KEYS) + tex_keys}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({'gt_root': str(args.gt_root), 'in_root': str(args.in_root), 'clips': args.clips,
                                    'configs': args.configs, 'crop': args.crop, 'methods': results}, indent=1))


if __name__ == '__main__':
    main()
