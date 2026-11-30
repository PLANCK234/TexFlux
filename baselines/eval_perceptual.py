"""Evaluate paired image sequences with LPIPS, TecoGAN-style tLP100, and FID.

Each --pair is SR_DIR GT_DIR. Frame correspondence is by sorted position, not
filename, because run.py produces 1-based output names. See EVAL_PERCEPTUAL.md.
"""
import argparse
import importlib.metadata
import json
import math
import sys
from pathlib import Path

IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}


def sorted_frames(directory):
    path = Path(directory)
    if not path.is_dir():
        raise ValueError(f'Not a frame directory: {path}')
    files = sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not files:
        raise ValueError(f'No readable image filenames found in {path}')
    return files


def crop_bounds(height, width, border, tecogan):
    if tecogan:
        # TecoGAN metrics.py crop_8x8: centered, divisible by 32, removing
        # at least 16 pixels in total from each axis.
        out_h = (height // 32) * 32
        out_w = (width // 32) * 32
        while out_h > height - 16:
            out_h -= 32
        while out_w > width - 16:
            out_w -= 32
        top, left = (height - out_h) // 2, (width - out_w) // 2
        bottom, right = top + out_h, left + out_w
    else:
        top, left, bottom, right = border, border, height - border, width - border
    if bottom - top < 64 or right - left < 64:
        raise ValueError('Cropped image must be at least 64x64 for LPIPS/AlexNet')
    return top, left, bottom, right


def version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return 'not installed'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pair', action='append', nargs=2, metavar=('SR_DIR', 'GT_DIR'), required=True,
                   help='Repeat for multiple clips; pairs are matched by lexicographic order')
    p.add_argument('--metrics', nargs='+', choices=['lpips', 'tlp', 'fid'], default=['lpips', 'tlp', 'fid'])
    p.add_argument('--device', default='cpu', help='Torch device, e.g. cpu or cuda')
    p.add_argument('--crop', type=int, default=4, help='HR pixels removed per side (default 4)')
    p.add_argument('--tecogan-crop', action='store_true', help='Use official TecoGAN spatial crop instead of --crop')
    p.add_argument('--skip-ends', type=int, default=0, help='Exclude this many frames at each end; TecoGAN uses 2')
    p.add_argument('--lpips-version', choices=['0.0', '0.1'], default='0.1')
    p.add_argument('--fid-weights', help='Optional local torch-fidelity Inception weight file')
    p.add_argument('--out', help='New JSON output file; refuses to overwrite')
    args = p.parse_args()
    if args.crop < 0 or args.skip_ends < 0:
        p.error('--crop and --skip-ends must be nonnegative')
    if args.out and Path(args.out).exists():
        p.error('--out already exists; refusing to overwrite')
    selected = set(args.metrics)
    pairs = []
    for sr_dir, gt_dir in args.pair:
        sr, gt = sorted_frames(sr_dir), sorted_frames(gt_dir)
        if len(sr) != len(gt):
            raise ValueError(f'Frame count mismatch: {sr_dir} has {len(sr)}, {gt_dir} has {len(gt)}')
        if len(sr) <= 2 * args.skip_ends:
            raise ValueError(f'No frames remain after --skip-ends in {sr_dir}')
        end = len(sr) - args.skip_ends
        pairs.append((sr_dir, gt_dir, sr[args.skip_ends:end], gt[args.skip_ends:end]))
    if 'tlp' in selected and any(len(sr) < 2 for _, _, sr, _ in pairs):
        raise ValueError('tLP needs at least two retained frames in every clip')
    if 'fid' in selected and sum(len(sr) for _, _, sr, _ in pairs) < 2:
        raise ValueError('FID needs at least two images in each distribution; many more are recommended')

    # Lazy imports let argument errors be reported before downloading model weights.
    import cv2
    import numpy as np
    import torch
    model = None
    if selected & {'lpips', 'tlp'}:
        import lpips
        model = lpips.LPIPS(net='alex', version=args.lpips_version, verbose=False).to(args.device).eval()
    fid = None
    if 'fid' in selected:
        from torchmetrics.image.fid import FrechetInceptionDistance
        kwargs = {'feature': 2048, 'normalize': False}
        if args.fid_weights:
            kwargs['feature_extractor_weights_path'] = args.fid_weights
        fid = FrechetInceptionDistance(**kwargs).set_dtype(torch.float64).to(args.device)

    clip_results, all_lpips, all_tlp = [], [], []
    with torch.inference_mode():
        for sr_dir, gt_dir, sr_files, gt_files in pairs:
            local_lpips, local_tlp = [], []
            previous_sr, previous_gt = None, None
            dimensions = None
            for index, (sr_file, gt_file) in enumerate(zip(sr_files, gt_files)):
                sr = cv2.imread(str(sr_file), cv2.IMREAD_COLOR)
                gt = cv2.imread(str(gt_file), cv2.IMREAD_COLOR)
                if sr is None or gt is None:
                    raise ValueError(f'Cannot read {sr_file} or {gt_file}')
                if sr.shape != gt.shape:
                    raise ValueError(f'Frame size mismatch: {sr_file} {sr.shape}, {gt_file} {gt.shape}')
                if dimensions is None:
                    dimensions = sr.shape[:2]
                elif dimensions != sr.shape[:2]:
                    raise ValueError(f'Frame dimensions vary within clip: {sr_file}')
                top, left, bottom, right = crop_bounds(*sr.shape[:2], args.crop, args.tecogan_crop)
                # OpenCV reads BGR. Both perceptual models require RGB.
                sr = np.ascontiguousarray(sr[top:bottom, left:right, ::-1])
                gt = np.ascontiguousarray(gt[top:bottom, left:right, ::-1])
                sr_byte = torch.from_numpy(sr).permute(2, 0, 1).unsqueeze(0).to(args.device)
                gt_byte = torch.from_numpy(gt).permute(2, 0, 1).unsqueeze(0).to(args.device)
                if fid is not None:
                    fid.update(gt_byte, real=True)
                    fid.update(sr_byte, real=False)
                if model is not None:
                    # LPIPS takes floating point RGB in [-1, 1].
                    sr_float = sr_byte.float().div(127.5).sub(1.0)
                    gt_float = gt_byte.float().div(127.5).sub(1.0)
                    if 'lpips' in selected:
                        local_lpips.append(float(model(gt_float, sr_float).item()))
                    if 'tlp' in selected and previous_sr is not None:
                        gt_change = model(previous_gt, gt_float).item()
                        sr_change = model(previous_sr, sr_float).item()
                        local_tlp.append(float(abs(gt_change - sr_change) * 100))
                    previous_sr, previous_gt = sr_float, gt_float
            all_lpips.extend(local_lpips)
            all_tlp.extend(local_tlp)
            clip_results.append({
                'sr_dir': sr_dir, 'gt_dir': gt_dir, 'frames': len(sr_files),
                'first_sr': sr_files[0].name, 'first_gt': gt_files[0].name,
                'last_sr': sr_files[-1].name, 'last_gt': gt_files[-1].name,
                'original_hw': list(dimensions), 'crop_bounds_top_left_bottom_right': [top, left, bottom, right],
                'lpips_mean': sum(local_lpips) / len(local_lpips) if local_lpips else None,
                'tlp100_mean': sum(local_tlp) / len(local_tlp) if local_tlp else None,
                'temporal_pairs': len(local_tlp),
            })
            print(f'Evaluated {sr_dir}: {len(sr_files)} frames', file=sys.stderr, flush=True)
        fid_value = float(fid.compute().item()) if fid is not None else None
    if fid_value is not None and not math.isfinite(fid_value):
        raise ValueError('FID returned a non-finite result; sample covariance may be unstable')
    total = sum(len(sr) for _, _, sr, _ in pairs)
    report = {
        'protocol': {
            'pairing': 'lexically sorted position within each clip; verify frame correspondence',
            'lpips_backbone': 'alex', 'lpips_version': args.lpips_version,
            'color': 'RGB', 'lpips_input_range': '[-1,1]',
            'temporal_metric': '100 * abs(LPIPS(GT[t-1],GT[t]) - LPIPS(SR[t-1],SR[t]))',
            'crop': 'TecoGAN center crop to multiples of 32 with >=16 total pixels removed per axis' if args.tecogan_crop else f'{args.crop} pixels each side',
            'skip_ends': args.skip_ends, 'device': args.device,
            'fid_feature': 'torchmetrics torch-fidelity Inception v3, 2048',
            'fid_sample_count_per_distribution': total if fid is not None else None,
            'fid_warning': 'Short or correlated video sequences yield unstable FID; do not compare different sample sets.' if fid is not None else None,
            'versions': {x: version(x) for x in ['torch', 'torchvision', 'lpips', 'torchmetrics', 'torch-fidelity']},
        },
        'aggregate': {
            'clips': len(pairs), 'frames': total,
            'lpips_frame_weighted_mean': sum(all_lpips) / len(all_lpips) if all_lpips else None,
            'tlp100_pair_weighted_mean': sum(all_tlp) / len(all_tlp) if all_tlp else None,
            'fid_pooled': fid_value,
        },
        'clips': clip_results,
    }
    output = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.out:
        Path(args.out).write_text(output + '\n', encoding='utf-8')
    print(output)


if __name__ == '__main__':
    main()
