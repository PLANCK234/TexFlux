"""Temporal-consistency diagnostics on saved frame sequences (with HR GT).

tLP100 (TecoGAN) is an absolute difference, so it cannot tell flicker (output
changes more than GT) from over-smoothing / temporal "sticking" (output
changes less). This script reports, per method and adjacent frame pair:

* ``tlp100``: 100*|d_SR - d_GT| with d = LPIPS(frame[t-1], frame[t]) (as benchmark.py)
* ``tlp100_signed``: 100*(d_SR - d_GT); > 0 means more perceptual change than GT
* ``tof``: mean |OF_SR - OF_GT|, OpenCV DIS flow between frames t-1 -> t of the
  output and of the GT (in the spirit of TecoGAN's tOF; not its exact code)
* ``warp_error``: mean |SR_t - warp(SR_{t-1}, F_GT)| (0..255) on pixels that pass
  a forward-backward check of the GT flow; ``warp_error_gt`` is the same for
  the GT itself (non-zero because of lighting, blur, flow errors)

Metrics use the RGB frames with --crop pixels removed per edge.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from analyze_edvr import occlusion_mask, warp

EXTS = {'.png', '.jpg', '.jpeg'}


def frames(folder):
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in EXTS)
    if not files:
        raise ValueError(f'No frames in {folder}')
    return files


def flow(a, b):
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    return dis.calc(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gt', required=True, help='GT frame directory')
    p.add_argument('--method', action='append', required=True, help='LABEL=frame_dir')
    p.add_argument('--crop', type=int, default=4)
    p.add_argument('--device', default='cuda')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error(f'{args.out} exists')
    import lpips
    net = lpips.LPIPS(net='alex', version='0.1', verbose=False).to(args.device).eval()
    c = args.crop

    def load(path):
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        return image[c:-c, c:-c] if c else image

    def lp(a, b):
        ta, tb = [torch.from_numpy(np.ascontiguousarray(x[..., ::-1])).permute(2, 0, 1)[None].float()
                  .div(127.5).sub(1).to(args.device) for x in (a, b)]
        with torch.inference_mode():
            return float(net(ta, tb).item())

    gt_files = frames(args.gt)
    gt = [load(f) for f in gt_files]
    gt_info = []
    for t in range(1, len(gt)):
        f_bw = flow(gt[t], gt[t - 1])  # t -> t-1: GT[t](p) ~ GT[t-1](p + f_bw)
        f_fw = flow(gt[t - 1], gt[t])
        valid = ~occlusion_mask(f_bw, f_fw)
        g_err = np.abs(gt[t].astype(np.float32) - warp(gt[t - 1], f_bw).astype(np.float32)).mean(-1)
        gt_info.append({'flow_fw': f_fw, 'flow_bw': f_bw, 'valid': valid, 'lp': lp(gt[t - 1], gt[t]),
                        'warp_error_gt': float(g_err[valid].mean())})
    print(f'GT flows done for {args.gt}', file=sys.stderr, flush=True)

    report = {'gt': args.gt, 'crop': c, 'pairs': len(gt_info), 'methods': {}}
    for item in args.method:
        label, folder = item.split('=', 1)
        files = frames(folder)
        if len(files) != len(gt_files):
            raise ValueError(f'{label}: {len(files)} frames vs {len(gt_files)} GT')
        sr = [load(f) for f in files]
        rows = {'tlp100': [], 'tlp100_signed': [], 'tof': [], 'warp_error': []}
        for t in range(1, len(sr)):
            g = gt_info[t - 1]
            d = lp(sr[t - 1], sr[t]) - g['lp']
            rows['tlp100'].append(abs(d) * 100)
            rows['tlp100_signed'].append(d * 100)
            rows['tof'].append(float(np.linalg.norm(flow(sr[t - 1], sr[t]) - g['flow_fw'], axis=-1).mean()))
            err = np.abs(sr[t].astype(np.float32) - warp(sr[t - 1], g['flow_bw']).astype(np.float32)).mean(-1)
            rows['warp_error'].append(float(err[g['valid']].mean()))
        summary = {k: float(np.mean(v)) for k, v in rows.items()}
        summary['warp_error_gt'] = float(np.mean([g['warp_error_gt'] for g in gt_info]))
        report['methods'][label] = {'summary': summary, 'per_pair': rows}
        print(f'{label:20s} ' + ' '.join(f'{k} {v:.4f}' for k, v in summary.items()), file=sys.stderr, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
