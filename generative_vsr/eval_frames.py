"""Score saved frame folders, and fusions of them, with exactly the vsr_reproduction metrics (same JSON schema as benchmark.py).

  --method NAME=<root>            frames in <root>/<clip>/*.png
  --method NAME=<root>::<sub>     frames in <root>/<clip>/<sub>/*.png (benchmark.py layout)
  --fuse NAME=STRUCT,DETAIL,sigma[,gain[,temporal]]   fusion (fuse.py) of two --method/--source names, computed on the fly
  --bp NAME=SOURCE,N   N back-projection iterations (fuse.py) applied to a source or fusion name, needs --lr-root
  --control NAME=SOURCE,usm,sigma,strength | SOURCE,noise,std   controls: unsharp masking / white noise added to a source
  --source                        like --method but not scored itself
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'vsr_reproduction'))
from benchmark import FRAME_KEYS, Perceptual, TemporalExtra, mean, read_dir  # noqa: E402
from metrics import GPUMetrics, null_inf  # noqa: E402

from fuse import backproject, fused  # noqa: E402


def control(frames, kind, *numbers):
    rng = np.random.default_rng(0)
    for f in frames:
        f = f.astype(np.float32)
        if kind == 'usm':
            sigma, strength = numbers
            out = f + strength * (f - cv2.GaussianBlur(f, (0, 0), sigma))
        elif kind == 'noise':
            out = f + rng.normal(0, numbers[0], f.shape).astype(np.float32)
        else:
            raise ValueError(kind)
        yield np.clip(np.rint(out), 0, 255).astype(np.uint8)


def split(item):
    name, value = item.split('=', 1)
    return name, value


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--name', required=True)
    p.add_argument('--gt-root', type=Path, required=True)
    p.add_argument('--clips', nargs='+', required=True)
    p.add_argument('--method', action='append', type=split, default=[])
    p.add_argument('--source', action='append', type=split, default=[])
    p.add_argument('--fuse', action='append', type=split, default=[])
    p.add_argument('--lr-root', type=Path, help='LR frames for _bpN names')
    p.add_argument('--control', action='append', type=split, default=[])
    p.add_argument('--bp', action='append', type=split, default=[], help='NAME=SOURCE,iterations (back-projection of a source)')
    p.add_argument('--max-frames', type=int)
    p.add_argument('--crop', type=int, default=4)
    p.add_argument('--no-fid', action='store_true')
    p.add_argument('--temporal-extra', action='store_true')
    p.add_argument('--save-dir', type=Path, help='Save fused frames/previews under <save-dir>/<clip>/<name>/')
    p.add_argument('--save-fused', nargs='*', default=[], help='Fusion names to save completely')
    p.add_argument('--png-frames', nargs='*', type=int, help='1-based frames to save as PNG (default: all)')
    p.add_argument('--device', default='cuda')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error(f'{args.out} exists; refusing to overwrite')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    roots = dict(args.source + args.method)
    names = [n for n, _ in args.method] + [n for n, _ in args.fuse] + [n for n, _ in args.bp] + [n for n, _ in args.control]
    metric = GPUMetrics(args.device)
    perceptual = Perceptual(args.device, args.crop, [] if args.no_fid else names)
    extra = TemporalExtra(args.crop) if args.temporal_extra else None
    results = {n: {'description': v, 'per_clip': {}, 'per_frame': {}} for n, v in args.method + args.fuse + args.bp + args.control}
    t_start = time.time()

    def folder_of(name, clip):
        root, _, sub = roots[name].partition('::')
        return Path(root) / clip / sub

    for clip in args.clips:
        gt = read_dir(args.gt_root / clip)[:args.max_frames]
        cache = {}

        def frames(name):
            if name not in cache:
                cache[name] = read_dir(folder_of(name, clip))[:args.max_frames]
                if len(cache[name]) != len(gt):
                    raise ValueError(f'{name} {clip}: {len(cache[name])} frames vs {len(gt)} GT')
            return cache[name]

        gt_gpu = [torch.from_numpy(g).to(args.device) for g in gt]
        gt_bytes = [perceptual.byte(g) for g in gt_gpu]
        gt_change = [None] + [perceptual.distance(perceptual.to_float(gt_bytes[i - 1]), perceptual.to_float(gt_bytes[i]))
                              for i in range(1, len(gt))]
        gt_flows = [None] + [extra.gt_pair(gt[i - 1], gt[i]) if extra else None for i in range(1, len(gt))]
        if perceptual.fid:
            first = perceptual.fid[names[0]]
            for g in gt_bytes:
                first.update(g, real=True)
        fuse_specs, bp_specs, control_specs = dict(args.fuse), dict(args.bp), dict(args.control)
        for name in names:
            if name in fuse_specs:
                a, b, *numbers = fuse_specs[name].split(',')
                generator = fused(frames(a), frames(b), *map(float, numbers))
            elif name in control_specs:
                src, kind, *numbers = control_specs[name].split(',')
                generator = control(frames(src), kind, *map(float, numbers))
            elif name in bp_specs:
                src, n_it = bp_specs[name].split(',')
                lr = read_dir(args.lr_root / clip)[:args.max_frames]
                if src in fuse_specs:
                    a, b, *numbers = fuse_specs[src].split(',')
                    base = fused(frames(a), frames(b), *map(float, numbers))
                else:
                    base = iter(frames(src))
                generator = (backproject(f, l, int(n_it)) for f, l in zip(base, lr))
            else:
                generator = iter(frames(name))
            save = args.save_dir is not None and name in args.save_fused
            writer = None
            rows = {k: [] for k in FRAME_KEYS}
            prev, prev_np = None, None
            for i, sr in enumerate(generator):
                if sr.shape != gt[i].shape:
                    raise ValueError(f'{name} {clip}: {sr.shape} vs {gt[i].shape}')
                sr_gpu = torch.from_numpy(sr).to(args.device)
                scores = metric.all_protocols(sr_gpu, gt_gpu[i], args.crop)
                for prefix in ('part1', 'basicsr_rgb', 'basicsr_y'):
                    rows[f'{prefix}_psnr_db'].append(null_inf(scores[prefix][0]))
                    rows[f'{prefix}_ssim'].append(scores[prefix][1])
                byte = perceptual.byte(sr_gpu)
                cur = perceptual.to_float(byte)
                rows['lpips'].append(perceptual.distance(perceptual.to_float(gt_bytes[i]), cur))
                if prev is not None:
                    signed = (perceptual.distance(prev, cur) - gt_change[i]) * 100
                    rows['tlp100'].append(abs(signed))
                    rows['tlp100_signed'].append(signed)
                    if extra:
                        tof, err = extra.scores(prev_np, sr, gt_flows[i])
                        rows['tof'].append(tof)
                        rows['warp_error'].append(err)
                prev, prev_np = cur, sr
                if name in perceptual.fid:
                    perceptual.fid[name].update(byte, real=False)
                if save:
                    out = args.save_dir / clip / name
                    out.mkdir(parents=True, exist_ok=True)
                    if not args.png_frames or i + 1 in args.png_frames:
                        cv2.imwrite(str(out / f'{i + 1:06d}.png'), sr)
                    if writer is None:
                        writer = cv2.VideoWriter(str(out / 'preview.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 24,
                                                 (sr.shape[1], sr.shape[0]))
                    writer.write(sr)
            if writer is not None:
                writer.release()
            summary = {k: mean(v) for k, v in rows.items()}
            summary['frames'] = len(gt)
            results[name]['per_clip'][clip] = summary
            results[name]['per_frame'][clip] = rows
            print(f'[{time.time() - t_start:6.0f}s] {clip} {name:26s} PSNR {summary["part1_psnr_db"] or float("inf"):.3f} SSIM '
                  f'{summary["part1_ssim"]:.4f} LPIPS {summary["lpips"]:.4f} tLP {summary["tlp100"]:.3f} '
                  f'({summary["tlp100_signed"]:+.3f}) tOF {summary["tof"] or 0:.3f} warp {summary["warp_error"] or 0:.3f}',
                  file=sys.stderr, flush=True)
    if perceptual.fid:
        perceptual.share_real_statistics()
    for name in names:
        clips = results[name]['per_clip']
        results[name]['mean_over_clips'] = {k: mean([c[k] for c in clips.values()]) for k in FRAME_KEYS}
        results[name]['fid'] = float(perceptual.fid[name].compute().item()) if name in perceptual.fid else None
    report = {'dataset': args.name, 'gt_root': str(args.gt_root), 'clips': args.clips, 'crop': args.crop,
              'max_frames': args.max_frames, 'sources': roots, 'methods': results}
    args.out.write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8')
    for name in names:
        s = results[name]['mean_over_clips']
        print(f'{name:28s} ' + ' '.join(f'{k} {s[k]:.4f}' for k in ('part1_psnr_db', 'part1_ssim', 'lpips', 'tlp100',
                                        'tlp100_signed', 'tof', 'warp_error') if s[k] is not None), results[name]['fid'])


if __name__ == '__main__':
    main()
