"""Vimeo90K-T benchmark: centre frame (im4) of each septuplet, as in EDVR/BasicSR.

The copy we used is TOFlow's ``vimeo_super_resolution_test``: 7 LR frames in
``low_resolution/`` (112x64, MATLAB bicubic of the GT, see
check_degradation.py) and only ``im4.png`` in ``target/`` (448x256).
Single-image baselines use im4; ``temporal`` uses im3-im5; EDVR-Vimeo uses
im1-im7; EDVR-REDS uses im2-im6. Scores: BasicSR Y and RGB (crop 0), baselines
RGB (--crop), LPIPS (--crop) and FID pooled over all centre frames.

LPIPS and FID run in batches of --batch clips. A checkpoint is written every
--checkpoint-every clips; rerun with --resume to continue after an interruption.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import torch

from benchmark import Perceptual, mean
from methods import DESCRIPTIONS, METHODS, MethodBank
from metrics import GPUMetrics, null_inf

KEYS = ['basicsr_y_psnr_db', 'basicsr_y_ssim', 'basicsr_rgb_psnr_db', 'basicsr_rgb_ssim',
        'part1_psnr_db', 'part1_ssim', 'lpips']
DEFAULT_METHODS = ['bicubic', 'lanczos', 'temporal', 'edsr', 'edvr_reds', 'edvr_vimeo']
FID_STATES = ('real_features_sum', 'real_features_cov_sum', 'real_features_num_samples',
              'fake_features_sum', 'fake_features_cov_sum', 'fake_features_num_samples')


def read(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'Cannot read {path}')
    return image


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True, help='vimeo90k_test directory')
    p.add_argument('--list', type=Path, help='Clip list (default: ROOT/sep_testlist.txt)')
    p.add_argument('--limit', type=int, help='Only the first N clips (for quick checks)')
    p.add_argument('--methods', nargs='+', choices=METHODS, default=DEFAULT_METHODS)
    p.add_argument('--edsr-checkpoint')
    p.add_argument('--edvr-reds-checkpoint')
    p.add_argument('--edvr-vimeo-checkpoint')
    p.add_argument('--tecogan-weights', help='TecoGAN weights .npz (tecogan_verify_tf.py --export)')
    p.add_argument('--device', default='cuda')
    p.add_argument('--crop', type=int, default=4)
    p.add_argument('--no-fid', action='store_true')
    p.add_argument('--batch', type=int, default=64, help='Clips per LPIPS/FID batch')
    p.add_argument('--checkpoint-every', type=int, default=500)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--save-dir', type=Path, help='Save all 7 SR frames of --save-clips here')
    p.add_argument('--save-clips', nargs='*', default=[])
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error(f'{args.out} exists; refusing to overwrite')
    if args.save_clips and not args.save_dir:
        p.error('--save-clips needs --save-dir')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.out.with_name(args.out.name + '.ckpt.pt')
    clips = [line.strip() for line in (args.list or args.root / 'sep_testlist.txt').read_text().splitlines() if line.strip()]
    if args.limit:
        clips = clips[:args.limit]

    bank = MethodBank(args.methods, args.device, args.edsr_checkpoint, args.edvr_reds_checkpoint,
                      args.edvr_vimeo_checkpoint, args.tecogan_weights)
    metric = GPUMetrics(args.device)
    perceptual = Perceptual(args.device, args.crop, [] if args.no_fid else args.methods)
    per_clip = {m: {k: [] for k in KEYS + ['seconds']} for m in args.methods}
    done = 0
    if args.resume and ckpt_path.exists():
        state = torch.load(ckpt_path, map_location=args.device, weights_only=False)
        if state['clips'] != clips or state['methods'] != args.methods:
            raise ValueError('Checkpoint was made with a different clip list or method set')
        per_clip, done = state['per_clip'], state['done']
        for m, states in state['fid'].items():
            for name, value in states.items():
                setattr(perceptual.fid[m], name, value)
        print(f'resumed after {done} clips', file=sys.stderr, flush=True)

    pending = {'gt': [], **{m: [] for m in args.methods}}  # cropped RGB uint8 (1,3,h,w) awaiting LPIPS/FID
    first_fid = next(iter(perceptual.fid), None)

    def flush():
        if not pending['gt']:
            return
        gt = torch.cat(pending['gt'])
        if first_fid:
            perceptual.fid[first_fid].update(gt, real=True)  # shared by all methods at the end
        gt_float = perceptual.to_float(gt)
        for m in args.methods:
            sr = torch.cat(pending[m])
            with torch.inference_mode():
                per_clip[m]['lpips'].extend(perceptual.lpips(gt_float, perceptual.to_float(sr)).flatten().tolist())
            if m in perceptual.fid:
                perceptual.fid[m].update(sr, real=False)
            pending[m] = []
        pending['gt'] = []

    started = time.time()
    for n, clip in enumerate(clips[done:], done + 1):
        lr = [read(args.root / 'low_resolution' / clip / f'im{i}.png') for i in range(1, 8)]
        gt = read(args.root / 'target' / clip / 'im4.png')
        gt_gpu = torch.from_numpy(gt).to(args.device)
        pending['gt'].append(perceptual.byte(gt_gpu))
        for method in args.methods:
            t0 = time.perf_counter()
            sr = bank.center(method, lr)
            seconds = time.perf_counter() - t0
            if sr.shape != gt.shape:
                raise ValueError(f'{clip} {method}: {sr.shape} vs {gt.shape}')
            sr_gpu = torch.from_numpy(sr).to(args.device)
            s = metric.all_protocols(sr_gpu, gt_gpu, args.crop)
            row = per_clip[method]
            for key, (psnr, ssim) in (('basicsr_y', s['basicsr_y']), ('basicsr_rgb', s['basicsr_rgb']),
                                      ('part1', s['part1'])):
                row[f'{key}_psnr_db'].append(null_inf(psnr))
                row[f'{key}_ssim'].append(ssim)
            row['seconds'].append(seconds)
            pending[method].append(perceptual.byte(sr_gpu))
        if clip in args.save_clips:
            for method in args.methods:
                folder = args.save_dir / clip.replace('/', '_') / method
                folder.mkdir(parents=True, exist_ok=True)
                for i, sr in enumerate(bank.sequence(method, lr), 1):
                    if not cv2.imwrite(str(folder / f'{i:06d}.png'), sr):
                        raise OSError('Failed to write frame')
        if len(pending['gt']) >= args.batch or n == len(clips):
            flush()
        if n % 250 == 0 or n == len(clips):
            rate = (n - done) / (time.time() - started)
            status = ' '.join(f'{m}={mean(per_clip[m]["basicsr_y_psnr_db"]):.3f}' for m in args.methods)
            print(f'[{time.time() - started:6.0f}s] {n}/{len(clips)} ({rate:.2f} clips/s) Y-PSNR {status}',
                  file=sys.stderr, flush=True)
        if n % args.checkpoint_every == 0 and n < len(clips):
            flush()
            fid_states = {m: {k: getattr(f, k).clone() for k in FID_STATES} for m, f in perceptual.fid.items()}
            torch.save({'clips': clips, 'methods': args.methods, 'done': n, 'per_clip': per_clip, 'fid': fid_states},
                       ckpt_path)

    flush()
    perceptual.share_real_statistics()
    import importlib.metadata as md
    summary = {m: {**{k: mean(v[k]) for k in KEYS}, 'seconds_per_clip': mean(v['seconds']),
                   'fid': float(perceptual.fid[m].compute().item()) if m in perceptual.fid else None}
               for m, v in per_clip.items()}
    report = {
        'dataset': 'Vimeo90K-T (TOFlow vimeo_super_resolution_test)', 'root': str(args.root),
        'clips': clips,
        'protocol': {
            'frame': 'centre frame im4 only; target/ has no other GT frames',
            'basicsr_y': 'BasicSR calculate_psnr/ssim, Y channel, crop_border 0 (EDVR paper Vimeo90K-T protocol)',
            'basicsr_rgb': 'same on RGB',
            'part1': f'RGB, {args.crop} px crop, skimage SSIM (baselines protocol)',
            'lpips': f'AlexNet v0.1, {args.crop} px crop, batched',
            'fid': f'torchmetrics 2048-d, centre frames pooled ({len(clips)} per distribution), {args.crop} px crop',
            'aggregation': 'mean over clips', 'edvr_configs': bank.configs,
            'seconds_per_clip': 'time to produce the SR centre frame incl. host-device copies; shared GPU',
            'versions': {x: md.version(x) for x in ['torch', 'torchvision', 'lpips', 'torchmetrics']},
            'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        'methods': {m: {'description': DESCRIPTIONS[m], 'summary': summary[m], 'per_clip': per_clip[m]}
                    for m in args.methods},
    }
    args.out.write_text(json.dumps(report, allow_nan=False) + '\n', encoding='utf-8')
    if ckpt_path.exists():
        ckpt_path.unlink()
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
