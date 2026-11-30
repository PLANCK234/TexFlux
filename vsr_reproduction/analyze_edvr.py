"""Look inside EDVR: PCD offsets vs. optical flow, TSA attention, and speed.

1. Offsets. Forward hooks capture the L1 (full LR resolution) pyramid DCN of
   PCD, which samples the *unaligned* neighbour features. Its modulation-
   weighted mean offset over 8 groups x 9 kernel points is the average shift of
   the sampling grid, in LR pixels. It is compared with DIS optical flow
   (OpenCV) computed on the HR ground truth from the centre frame to the
   neighbour, downsampled to the LR grid and divided by 4. Agreement is
   measured by end-point error and cosine similarity on moving pixels.
2. Attention. TSA's per-pixel temporal attention sigmoid(<emb_i, emb_ref>) is
   averaged per window position and related to how well the neighbour can be
   explained by flow warping (photometric residual |centre - warp(nbr)|).
3. Speed and size. Parameters and median GPU latency (fp32, batch 1,
   synchronised, after warm-up) on a 320x180 LR input for EDSR and EDVR.
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'baselines'))
import run as part1  # noqa: E402

from benchmark import read_dir  # noqa: E402
from edvr_arch import generate_frame_indices, load_edvr, to_tensor  # noqa: E402


def dis_flow(a_bgr, b_bgr):
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    return dis.calc(cv2.cvtColor(a_bgr, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b_bgr, cv2.COLOR_BGR2GRAY), None)


def lr_flow(gt_center, gt_neighbor, lr_hw):
    """DIS flow centre->neighbour on HR, as (dx, dy) in LR pixels on the LR grid."""
    flow = dis_flow(gt_center, gt_neighbor)
    flow = cv2.resize(flow, (lr_hw[1], lr_hw[0]), interpolation=cv2.INTER_AREA) / 4.0
    return flow


def warp(image, flow):
    h, w = flow.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(image, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def occlusion_mask(f_cn, f_nc):
    """Pixels of the centre frame with no reliable match in the neighbour.

    Forward-backward consistency (Sundaram et al., ECCV 2010):
    |f_cn + f_nc(p + f_cn)|^2 > 0.01 (|f_cn|^2 + |f_nc(p + f_cn)|^2) + 0.5,
    plus pixels whose match leaves the frame.
    """
    h, w = f_cn.shape[:2]
    back = warp(f_nc, f_cn)
    inconsistent = (np.sum((f_cn + back) ** 2, -1)
                    > 0.01 * (np.sum(f_cn ** 2, -1) + np.sum(back ** 2, -1)) + 0.5)
    gx, gy = np.meshgrid(np.arange(w), np.arange(h))
    tx, ty = gx + f_cn[..., 0], gy + f_cn[..., 1]
    outside = (tx < 0) | (tx > w - 1) | (ty < 0) | (ty > h - 1)
    return inconsistent | outside


def flow_to_color(flow, max_mag):
    """Middlebury-style HSV colour coding: hue = direction, value = magnitude."""
    mag, ang = cv2.cartToPolar(flow[..., 0].astype(np.float32), flow[..., 1].astype(np.float32))
    hsv = np.zeros((*flow.shape[:2], 3), np.uint8)
    hsv[..., 0] = (ang * 180 / np.pi / 2).astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = np.clip(mag / max(max_mag, 1e-6) * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


class Probe:
    """Collect the L1 DCN offsets and TSA attention of one EDVR forward pass."""

    def __init__(self, model):
        self.model, self.l1 = model, []
        self.handle = model.pcd_align.dcn_pack['l1'].conv_offset.register_forward_hook(
            lambda _m, _i, out: self.l1.append(out.detach()))

    @torch.inference_mode()
    def run(self, window, device):
        self.l1 = []
        self.model(to_tensor(window, device))
        offsets = []
        for out in self.l1:  # one call per window position, in order
            n = out.shape[1] // 3
            dg = n // 9
            h, w = out.shape[-2:]
            off = out[0, :2 * n].view(dg, 9, 2, h, w)  # torchvision layout: (dy, dx) per kernel point
            mask = torch.sigmoid(out[0, 2 * n:]).view(dg, 9, 1, h, w)
            mean = (off * mask).sum((0, 1)) / mask.sum((0, 1))  # (2, h, w): dy, dx
            offsets.append(np.stack([mean[1].cpu().numpy(), mean[0].cpu().numpy()], -1))  # (h, w, [dx, dy])
        attention = self.model.fusion.last_temporal_attention[0].cpu().numpy()  # (t, h, w)
        return offsets, attention


def latency(fn, warmup=5, repeat=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def gpu_load():
    """Snapshot of how busy the shared GPU is (other users' jobs distort latency)."""
    import subprocess
    try:
        util = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used', '--format=csv,noheader'],
                              capture_output=True, text=True, timeout=20).stdout.strip()
        apps = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'],
                              capture_output=True, text=True, timeout=20).stdout.split()
        return {'utilization_and_memory': util, 'compute_processes': len(apps)}
    except (OSError, subprocess.SubprocessError):
        return None


def measure_speed(model, args, repeats=3):
    """Median latency on a 320x180 LR input (REDS size), fp32, batch 1, synchronised."""
    device = torch.device(args.device)
    x5 = torch.rand(1, 5, 3, 180, 320, device=device)
    edsr = part1.load_edsr(args.edsr_checkpoint, 4, args.device)
    x1 = torch.rand(1, 3, 180, 320, device=device) * 255
    speed = {'gpu_load_before': gpu_load()}
    with torch.inference_mode():
        speed['edsr'] = {'params_m': sum(q.numel() for q in edsr.parameters()) / 1e6,
                         'latency_ms_320x180': 1000 * latency(lambda: edsr(x1), repeat=20 * repeats)}
        speed['edvr_reds'] = {'params_m': sum(q.numel() for q in model.parameters()) / 1e6,
                              'latency_ms_320x180': 1000 * latency(lambda: model(x5), repeat=20 * repeats)}
        if args.vimeo_checkpoint:
            vimeo, _ = load_edvr(args.vimeo_checkpoint, args.device)
            x7 = torch.rand(1, 7, 3, 180, 320, device=device)
            speed['edvr_vimeo'] = {'params_m': sum(q.numel() for q in vimeo.parameters()) / 1e6,
                                   'latency_ms_320x180': 1000 * latency(lambda: vimeo(x7), repeat=20 * repeats)}
            del vimeo
        torch.cuda.reset_peak_memory_stats()
        model(x5)
        torch.cuda.synchronize()
        speed['edvr_reds']['peak_memory_gb_320x180'] = torch.cuda.max_memory_allocated() / 1e9
    lr_img = (np.random.rand(180, 320, 3) * 255).astype(np.uint8)
    t0 = time.perf_counter()
    for _ in range(50):
        cv2.resize(lr_img, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    speed['bicubic_cpu'] = {'params_m': 0, 'latency_ms_320x180': 1000 * (time.perf_counter() - t0) / 50}
    speed['gpu_load_after'] = gpu_load()
    return speed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--speed-only', action='store_true', help='Only measure parameters/latency -> speed.json')
    p.add_argument('--no-speed', action='store_true', help='Skip latency measurement')
    p.add_argument('--lr-root')
    p.add_argument('--gt-root')
    p.add_argument('--clips', nargs='+', default=['000', '011', '015'])
    p.add_argument('--stride', type=int, default=10, help='Analyse every N-th frame')
    p.add_argument('--checkpoint', required=True, help='EDVR REDS checkpoint')
    p.add_argument('--edsr-checkpoint', required=True)
    p.add_argument('--vimeo-checkpoint', help='Optional, for latency/params only')
    p.add_argument('--figure', nargs=2, metavar=('CLIP', 'FRAME0'), help='Clip and 0-based frame for the figure')
    p.add_argument('--device', default='cuda')
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--moving-threshold', type=float, default=0.5, help='LR px; flow magnitude defining moving pixels')
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model, config = load_edvr(args.checkpoint, args.device)
    if args.speed_only:
        speed = measure_speed(model, args)
        (args.out_dir / 'speed.json').write_text(json.dumps(speed, indent=1) + '\n', encoding='utf-8')
        print(json.dumps(speed, indent=1))
        return
    if not (args.lr_root and args.gt_root):
        p.error('--lr-root and --gt-root are required unless --speed-only')
    probe = Probe(model)
    t, c = model.num_frame, model.center_frame_idx
    rel_positions = [i - c for i in range(t)]

    per_position = {r: {'epe_moving': [], 'cos_moving': [], 'epe_static': [], 'flow_mag_moving': [],
                        'offset_mag_moving': [], 'epe_visible': [], 'epe_occluded': [], 'occluded_fraction': [],
                        'attention_mean': [], 'attn_visible': [], 'attn_occluded': [],
                        'rel_attn_visible': [], 'rel_attn_occluded': [], 'rel_attn_residual_spearman': []}
                    for r in rel_positions}
    records, figure_data = [], None
    for clip in args.clips:
        lr, gt = read_dir(Path(args.lr_root) / clip), read_dir(Path(args.gt_root) / clip)
        for f in range(0, len(lr), args.stride):
            idx = generate_frame_indices(f, len(lr), t)
            offsets, attention = probe.run([lr[i] for i in idx], args.device)
            record = {'clip': clip, 'frame0': f, 'window': idx}
            for pos, (i, offset) in enumerate(zip(idx, offsets)):
                r = rel_positions[pos]
                stats = per_position[r]
                stats['attention_mean'].append(float(attention[pos].mean()))
                if r == 0:
                    record['center_offset_mean_abs'] = float(np.abs(offset).mean())
                    continue
                flow = lr_flow(gt[f], gt[i], lr[f].shape[:2])
                mag = np.linalg.norm(flow, axis=-1)
                moving = mag > args.moving_threshold
                err = np.linalg.norm(offset - flow, axis=-1)
                if moving.sum() > 50:
                    om = np.linalg.norm(offset, axis=-1)
                    cos = (offset * flow).sum(-1) / (om * mag + 1e-8)
                    stats['epe_moving'].append(float(err[moving].mean()))
                    stats['cos_moving'].append(float(cos[moving].mean()))
                    stats['flow_mag_moving'].append(float(mag[moving].mean()))
                    stats['offset_mag_moving'].append(float(om[moving].mean()))
                if (~moving).sum() > 50:
                    stats['epe_static'].append(float(err[~moving].mean()))
                occluded = occlusion_mask(flow, lr_flow(gt[i], gt[f], lr[f].shape[:2]))
                rel = attention[pos] / attention[c]  # weight relative to the reference frame, same pixel
                stats['occluded_fraction'].append(float(occluded.mean()))
                if occluded.mean() > 0.005:
                    stats['epe_occluded'].append(float(err[occluded].mean()))
                    stats['attn_occluded'].append(float(attention[pos][occluded].mean()))
                    stats['rel_attn_occluded'].append(float(rel[occluded].mean()))
                stats['epe_visible'].append(float(err[~occluded].mean()))
                stats['attn_visible'].append(float(attention[pos][~occluded].mean()))
                stats['rel_attn_visible'].append(float(rel[~occluded].mean()))
                residual = np.abs(lr[f].astype(np.float32) - warp(lr[i], flow).astype(np.float32)).mean(-1)
                ranks_a = rel.ravel().argsort().argsort()
                ranks_r = residual.ravel().argsort().argsort()
                stats['rel_attn_residual_spearman'].append(float(np.corrcoef(ranks_a, ranks_r)[0, 1]))
                record[f'flow_mag_mean_{r:+d}'] = float(mag.mean())
                record[f'occluded_fraction_{r:+d}'] = float(occluded.mean())
            records.append(record)
            if args.figure and clip == args.figure[0] and f == int(args.figure[1]):
                flows = [lr_flow(gt[f], gt[i], lr[f].shape[:2]) for i in idx]
                occlusions = [occlusion_mask(fl, lr_flow(gt[i], gt[f], lr[f].shape[:2])) for fl, i in zip(flows, idx)]
                figure_data = (clip, f, idx, [lr[i] for i in idx], offsets, attention, flows, occlusions)
            print(f'{clip} frame {f}: window {idx}', file=sys.stderr, flush=True)
    probe.handle.remove()

    def agg(values):
        return {'mean': float(np.mean(values)), 'n': len(values)} if values else None
    summary = {f'{r:+d}': {k: agg(v) for k, v in s.items()} for r, s in per_position.items()}
    speed = None if args.no_speed else measure_speed(model, args)

    report = {'config': config, 'clips': args.clips, 'stride': args.stride,
              'moving_threshold_lr_px': args.moving_threshold,
              'flow_reference': 'OpenCV DIS (PRESET_MEDIUM) on HR GT, centre->neighbour, INTER_AREA to LR grid, /4',
              'offset_definition': 'L1 PCD DCN, modulation-weighted mean of 8x9 sampling offsets, LR px',
              'per_relative_position': summary, 'speed': speed,
              'gpu': torch.cuda.get_device_name(0), 'records': records}
    (args.out_dir / 'edvr_analysis.json').write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8')
    print(json.dumps({'per_relative_position': summary, 'speed': speed}, indent=1))

    if figure_data:
        draw_figure(figure_data, rel_positions, args.out_dir)


def draw_figure(data, rel_positions, out_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    clip, f, idx, window, offsets, attention, flows, occlusions = data
    neighbours = [k for k, r in enumerate(rel_positions) if r != 0]
    max_mag = max(np.percentile(np.linalg.norm(flows[k], axis=-1), 99) for k in neighbours)
    lo, hi = np.percentile(attention, 1), np.percentile(attention, 99)
    fig, axes = plt.subplots(len(rel_positions), 6, figsize=(24, 2.3 * len(rel_positions)), constrained_layout=True)
    for k, r in enumerate(rel_positions):
        err = np.linalg.norm(offsets[k] - flows[k], axis=-1)
        panels = [(window[k][..., ::-1], f'LR frame t{r:+d} (#{idx[k]})' + (' = reference' if r == 0 else ''), None),
                  (flow_to_color(flows[k], max_mag), f'DIS flow t→t{r:+d} (HR GT, /4)', None),
                  (flow_to_color(offsets[k], max_mag), f'EDVR L1 DCN mean offset t{r:+d}', None),
                  (err, f'|offset − flow| (LR px), mean {err.mean():.2f}', ('viridis', 0, 4)),
                  (occlusions[k], f'white = occluded / out of view ({100 * occlusions[k].mean():.1f}%)', ('gray', 0, 1)),
                  (attention[k], f'TSA temporal attention t{r:+d}, mean {attention[k].mean():.3f}', ('magma', lo, hi))]
        for col, (image, title, style) in enumerate(panels):
            ax = axes[k, col]
            if style:
                handle = ax.imshow(image, cmap=style[0], vmin=style[1], vmax=style[2])
                if col == 3:
                    err_handle = handle
                elif col == 5:
                    attn_handle = handle
            else:
                ax.imshow(image)
            ax.set_title(title, fontsize=9)
            ax.axis('off')
    fig.colorbar(err_handle, ax=axes[:, 3], shrink=0.5, label='LR px')
    fig.colorbar(attn_handle, ax=axes[:, 5], shrink=0.5, label='attention (1st-99th pct range)')
    fig.suptitle(f'REDS4 clip {clip}, centre frame #{f}. Flow and offsets share one colour wheel '
                 f'(hue = direction, full brightness = {max_mag:.1f} LR px)', fontsize=12)
    path = out_dir / f'edvr_alignment_{clip}_{f:03d}.png'
    fig.savefig(path, dpi=130)
    print(f'saved {path}', file=sys.stderr)


if __name__ == '__main__':
    main()
