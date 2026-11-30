"""Benchmark the baselines and EDVR on REDS-style clips under one protocol.

For every clip and method, SR frames are produced in memory and scored:
PSNR/SSIM under the baselines protocol (RGB, skimage SSIM, --crop) and the
BasicSR/EDVR-paper protocol (Gaussian SSIM, crop 0, RGB and Y), LPIPS
(AlexNet v0.1, RGB [-1,1], --crop), TecoGAN-style tLP100 and pooled FID,
with the same definitions as baselines/eval_perceptual.py. Frames and MP4
previews are written only for --save-clips, keeping disk use small.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from methods import DESCRIPTIONS, METHODS, MethodBank
from metrics import GPUMetrics, null_inf

EXTS = {'.png', '.jpg', '.jpeg', '.bmp'}
FRAME_KEYS = ['part1_psnr_db', 'part1_ssim', 'basicsr_rgb_psnr_db', 'basicsr_rgb_ssim',
              'basicsr_y_psnr_db', 'basicsr_y_ssim', 'lpips', 'tlp100', 'tlp100_signed', 'tof', 'warp_error']


class TemporalExtra:
    """tOF and GT-flow warping error, identical to temporal_metrics.py (computed in-process)."""

    def __init__(self, crop):
        from analyze_edvr import occlusion_mask, warp  # lazy: analyze_edvr imports this module
        from temporal_metrics import flow
        self.flow, self.warp, self.occlusion_mask, self.crop = flow, warp, occlusion_mask, crop

    def cropped(self, img):
        c = self.crop
        return img[c:-c, c:-c] if c else img

    def gt_pair(self, gt_prev, gt_cur):
        a, b = self.cropped(gt_prev), self.cropped(gt_cur)
        f_fw, f_bw = self.flow(a, b), self.flow(b, a)
        return f_fw, f_bw, ~self.occlusion_mask(f_bw, f_fw)

    def scores(self, sr_prev, sr_cur, gt_flows):
        f_fw, f_bw, valid = gt_flows
        a, b = self.cropped(sr_prev), self.cropped(sr_cur)
        tof = float(np.linalg.norm(self.flow(a, b) - f_fw, axis=-1).mean())
        err = np.abs(b.astype(np.float32) - self.warp(a, f_bw).astype(np.float32)).mean(-1)
        return tof, float(err[valid].mean())


def read_dir(path):
    files = sorted(p for p in Path(path).iterdir() if p.suffix.lower() in EXTS)
    if not files:
        raise ValueError(f'No frames in {path}')
    images = [cv2.imread(str(f), cv2.IMREAD_COLOR) for f in files]
    if any(i is None for i in images):
        raise ValueError(f'Unreadable frame in {path}')
    return images


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


class Perceptual:
    """LPIPS / tLP100 / FID with the conventions of baselines/eval_perceptual.py."""

    def __init__(self, device, crop, fid_methods):
        import lpips
        from torchmetrics.image.fid import FrechetInceptionDistance
        self.device, self.crop = device, crop
        self.lpips = lpips.LPIPS(net='alex', version='0.1', verbose=False).to(device).eval()
        self.fid = {m: FrechetInceptionDistance(feature=2048, normalize=False).set_dtype(torch.float64).to(device)
                    for m in fid_methods}

    def byte(self, img_bgr):
        """uint8 HxWx3 BGR (numpy, or torch on any device) -> cropped (1, 3, h, w) RGB uint8 on device."""
        c = self.crop
        if not torch.is_tensor(img_bgr):
            img_bgr = torch.from_numpy(np.ascontiguousarray(img_bgr))
        img = img_bgr.to(self.device)
        img = img[c:-c, c:-c] if c else img
        return img.flip(-1).permute(2, 0, 1).unsqueeze(0).contiguous()

    def share_real_statistics(self):
        """FID real (GT) features are identical for every method; copy them from the first one."""
        names = list(self.fid)
        for name in names[1:]:
            for state in ('real_features_sum', 'real_features_cov_sum', 'real_features_num_samples'):
                setattr(self.fid[name], state, getattr(self.fid[names[0]], state).clone())

    @staticmethod
    def to_float(byte):
        return byte.float().div(127.5).sub(1.0)

    @torch.inference_mode()
    def distance(self, a, b):
        return float(self.lpips(a, b).item())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--name', required=True, help='Dataset label stored in the JSON, e.g. REDS4')
    p.add_argument('--lr-root', required=True)
    p.add_argument('--gt-root', required=True)
    p.add_argument('--clips', nargs='+', required=True, help='Clip folder names, e.g. 000 011 015')
    p.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    p.add_argument('--edsr-checkpoint')
    p.add_argument('--edvr-reds-checkpoint')
    p.add_argument('--edvr-vimeo-checkpoint')
    p.add_argument('--tecogan-weights', help='TecoGAN weights .npz (tecogan_verify_tf.py --export)')
    p.add_argument('--device', default='cuda')
    p.add_argument('--crop', type=int, default=4, help='HR pixels per edge for baselines metrics, LPIPS and FID')
    p.add_argument('--no-fid', action='store_true')
    p.add_argument('--save-dir', type=Path, help='Where frames/previews of --save-clips go')
    p.add_argument('--save-clips', nargs='*', default=[])
    p.add_argument('--save-methods', nargs='*', help='Subset of --methods to save (default: all)')
    p.add_argument('--save-format', choices=['both', 'png', 'mp4'], default='both',
                   help='Lossless PNG frames, the lossy preview.mp4, or both')
    p.add_argument('--png-frames', nargs='*', type=int,
                   help='1-based frames to save as PNG (default: all); GT copies go to <save-dir>/<clip>/gt')
    p.add_argument('--temporal-extra', action='store_true',
                   help='Also compute tOF and GT-flow warping error (CPU optical flow; slower)')
    p.add_argument('--fps', type=float, default=24)
    p.add_argument('--out', type=Path, required=True, help='New JSON file (refuses to overwrite)')
    args = p.parse_args()
    if args.out.exists():
        p.error(f'{args.out} exists; refusing to overwrite')
    if args.save_clips and not args.save_dir:
        p.error('--save-clips needs --save-dir')
    if not set(args.save_clips) <= set(args.clips):
        p.error('--save-clips must be a subset of --clips')
    args.out.parent.mkdir(parents=True, exist_ok=True)

    bank = MethodBank(args.methods, args.device, args.edsr_checkpoint, args.edvr_reds_checkpoint,
                      args.edvr_vimeo_checkpoint, args.tecogan_weights)
    metric = GPUMetrics(args.device)
    perceptual = Perceptual(args.device, args.crop, [] if args.no_fid else args.methods)
    results = {m: {'description': DESCRIPTIONS[m], 'per_clip': {}, 'per_frame': {}} for m in args.methods}
    extra = TemporalExtra(args.crop) if args.temporal_extra else None
    started = time.time()

    for clip in args.clips:
        lr, gt = read_dir(Path(args.lr_root) / clip), read_dir(Path(args.gt_root) / clip)
        if len(lr) != len(gt):
            raise ValueError(f'{clip}: {len(lr)} LR vs {len(gt)} GT frames')
        if gt[0].shape[:2] != (4 * lr[0].shape[0], 4 * lr[0].shape[1]):
            raise ValueError(f'{clip}: GT is not exactly 4x LR')
        gt_gpu = [torch.from_numpy(g).to(args.device) for g in gt]  # uint8 HWC BGR, uploaded once per clip
        gt_bytes = [perceptual.byte(g) for g in gt_gpu]
        gt_change = [None] + [perceptual.distance(perceptual.to_float(gt_bytes[i - 1]), perceptual.to_float(gt_bytes[i]))
                              for i in range(1, len(gt))]
        if perceptual.fid:  # real statistics accumulated once (first method), shared before compute()
            first = perceptual.fid[next(iter(perceptual.fid))]
            for g in gt_bytes:
                first.update(g, real=True)
        if clip in args.save_clips and args.png_frames:
            gt_folder = args.save_dir / clip / 'gt'
            gt_folder.mkdir(parents=True, exist_ok=True)
            for k in args.png_frames:
                if 1 <= k <= len(gt):
                    cv2.imwrite(str(gt_folder / f'{k:06d}.png'), gt[k - 1])
        for method in args.methods:
            save = clip in args.save_clips and (args.save_methods is None or method in args.save_methods)
            folder = args.save_dir / clip / method if save else None
            if save:
                folder.mkdir(parents=True, exist_ok=False)
            writer = None
            rows = {k: [] for k in FRAME_KEYS}
            seconds, prev_sr, prev_sr_np = 0.0, None, None
            generator = bank.sequence(method, lr)
            for i in range(len(lr)):
                t0 = time.perf_counter()
                sr = next(generator)
                seconds += time.perf_counter() - t0
                if sr.shape != gt[i].shape:
                    raise ValueError(f'{method} {clip}: output {sr.shape} vs GT {gt[i].shape}')
                sr_gpu = torch.from_numpy(sr).to(args.device)
                scores = metric.all_protocols(sr_gpu, gt_gpu[i], args.crop)
                p1, rgb, y = scores['part1'], scores['basicsr_rgb'], scores['basicsr_y']
                sr_byte = perceptual.byte(sr_gpu)
                sr_float = perceptual.to_float(sr_byte)
                rows['part1_psnr_db'].append(null_inf(p1[0]))
                rows['part1_ssim'].append(p1[1])
                rows['basicsr_rgb_psnr_db'].append(null_inf(rgb[0]))
                rows['basicsr_rgb_ssim'].append(rgb[1])
                rows['basicsr_y_psnr_db'].append(null_inf(y[0]))
                rows['basicsr_y_ssim'].append(y[1])
                rows['lpips'].append(perceptual.distance(perceptual.to_float(gt_bytes[i]), sr_float))
                if prev_sr is not None:
                    signed = (perceptual.distance(prev_sr, sr_float) - gt_change[i]) * 100
                    rows['tlp100'].append(abs(signed))
                    rows['tlp100_signed'].append(signed)
                    if extra is not None:  # GT flows recomputed per method: caching 1080p flows costs ~10 GB
                        tof, warp_error = extra.scores(prev_sr_np, sr, extra.gt_pair(gt[i - 1], gt[i]))
                        rows['tof'].append(tof)
                        rows['warp_error'].append(warp_error)
                prev_sr, prev_sr_np = sr_float, sr
                if method in perceptual.fid:
                    perceptual.fid[method].update(sr_byte, real=False)
                if save:
                    write_png = args.save_format in ('png', 'both') and (not args.png_frames or i + 1 in args.png_frames)
                    if write_png and not cv2.imwrite(str(folder / f'{i + 1:06d}.png'), sr):
                        raise OSError('Failed to write frame')
                    if args.save_format == 'png':
                        continue
                    if writer is None:
                        writer = cv2.VideoWriter(str(folder / 'preview.mp4'), cv2.VideoWriter_fourcc(*'mp4v'),
                                                 args.fps, (sr.shape[1], sr.shape[0]))
                    writer.write(sr)
            if writer is not None:
                writer.release()
            if next(generator, None) is not None:
                raise RuntimeError(f'{method} produced more frames than input')
            summary = {k: mean(v) for k, v in rows.items()}
            summary.update({'frames': len(lr), 'temporal_pairs': len(rows['tlp100']), 'method_seconds': seconds})
            results[method]['per_clip'][clip] = summary
            results[method]['per_frame'][clip] = rows
            print(f'[{time.time() - started:7.0f}s] {clip} {method:18s} PSNR(p1) {summary["part1_psnr_db"]:.3f} '
                  f'PSNR(rgb) {summary["basicsr_rgb_psnr_db"]:.3f} SSIM(rgb) {summary["basicsr_rgb_ssim"]:.4f} '
                  f'LPIPS {summary["lpips"]:.4f} tLP {summary["tlp100"]:.3f} ({seconds / len(lr):.3f}s/f)',
                  file=sys.stderr, flush=True)
        del gt_bytes, gt_gpu

    perceptual.share_real_statistics()
    for method in args.methods:
        clips = results[method]['per_clip']
        results[method]['mean_over_clips'] = {k: mean([c[k] for c in clips.values()]) for k in FRAME_KEYS}
        results[method]['mean_over_clips']['seconds_per_frame'] = (
            sum(c['method_seconds'] for c in clips.values()) / sum(c['frames'] for c in clips.values()))
        results[method]['fid'] = float(perceptual.fid[method].compute().item()) if method in perceptual.fid else None

    import importlib.metadata as md
    report = {
        'dataset': args.name, 'lr_root': args.lr_root, 'gt_root': args.gt_root, 'clips': args.clips,
        'protocol': {
            'part1': f'RGB, {args.crop} px crop per edge, PSNR peak 255, skimage SSIM (7x7 uniform, sample covariance)',
            'basicsr_rgb': 'BasicSR calculate_psnr/ssim, crop_border 0, RGB, 11x11 Gaussian sigma 1.5 SSIM (EDVR REDS4 protocol)',
            'basicsr_y': 'Same on BT.601 Y channel (EDVR Vimeo90K-T/Vid4 protocol)',
            'lpips': f'AlexNet LPIPS v0.1, RGB [-1,1], {args.crop} px crop, frame mean',
            'tlp100': '100*|LPIPS(GT[t-1],GT[t]) - LPIPS(SR[t-1],SR[t])|, pair mean, no cross-clip pairs',
            'fid': f'torchmetrics 2048-d Inception, all frames pooled, {args.crop} px crop, float64',
            'aggregation': 'per-clip frame mean, then mean over clips',
            'seconds_per_frame': 'wall time of producing each SR frame incl. host-device copies; excludes I/O and metrics; shared GPU',
            'edvr_configs': bank.configs,
            'versions': {x: md.version(x) for x in ['torch', 'torchvision', 'lpips', 'torchmetrics', 'opencv-python-headless', 'numpy']},
            'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        'methods': results,
    }
    args.out.write_text(json.dumps(report, indent=1, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({m: {**r['mean_over_clips'], 'fid': r['fid']} for m, r in results.items()}, indent=2))


if __name__ == '__main__':
    main()
