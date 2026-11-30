"""Band-wise linear fusion a(f) E + b(f) S with weights fitted on the OTHER clips (leave one clip out), written as frames.

Same statistics as band_analysis.py (luma, Hann window, 16 radial bands, least squares against the GT of the fitting clips); weights are
interpolated linearly over radius and applied to each colour channel with reflect padding. The frame mean is taken from E. With --shrink
only E is used (a(f) E): the control that shows what re-scaling EDVR alone gives.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'vsr_reproduction'))
from benchmark import read_dir  # noqa: E402

from band_analysis import BANDS, PAIRS, ring_index, ring_sum, solve, spectrum  # noqa: E402

PAD = 32


def folder(spec, clip):
    root, _, sub = spec.partition('::')
    return Path(root) / clip / sub


def statistics(gt, e, s, crop, device):
    h, w = gt[0].shape[0] - 2 * crop, gt[0].shape[1] - 2 * crop
    window = torch.hann_window(h, periodic=False, device=device)[:, None] * torch.hann_window(w, periodic=False, device=device)
    idx = ring_index(h, w, device)
    acc = {k: torch.zeros(BANDS + 1, dtype=torch.float64, device=device) for k in PAIRS}
    for g, x, y in zip(gt, e, s):
        fg, fe, fs = (spectrum(f, window, crop, device) for f in (g, x, y))
        for k, (u, v) in {'gg': (fg, fg), 'ee': (fe, fe), 'ss': (fs, fs), 'eg': (fe, fg), 'sg': (fs, fg), 'es': (fe, fs)}.items():
            acc[k] += ring_sum(u, v, idx)
    return {k: v[:BANDS].cpu().numpy() for k, v in acc.items()}


def weight_map(values, h, w, device):
    fy, fx = torch.fft.fftfreq(h)[:, None].numpy(), torch.fft.rfftfreq(w)[None].numpy()
    centres = (np.arange(BANDS) + 0.5) * 0.5 / BANDS
    return torch.from_numpy(np.interp(np.sqrt(fy ** 2 + fx ** 2), centres, values).astype(np.float32)).to(device)


def apply(e, s, a, b, device):
    out = []
    for x, y in zip(e, s):
        pads = [torch.from_numpy(cv2.copyMakeBorder(f, PAD, PAD, PAD, PAD, cv2.BORDER_REFLECT_101).astype(np.float32)).to(device).permute(2, 0, 1)
                for f in (x, y)]
        means = [p.mean((1, 2), keepdim=True) for p in pads]
        h, w = pads[0].shape[1:]
        wa, wb = weight_map(a, h, w, device), weight_map(b, h, w, device)
        z = torch.fft.irfft2(wa * torch.fft.rfft2(pads[0] - means[0]) + wb * torch.fft.rfft2(pads[1] - means[1]), s=(h, w)) + means[0]
        out.append(z[:, PAD:-PAD, PAD:-PAD].clamp(0, 255).round().byte().permute(1, 2, 0).cpu().numpy())
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--gt-root', type=Path, required=True)
    p.add_argument('--clips', nargs='+', required=True)
    p.add_argument('--faithful', required=True, help='root[::sub]')
    p.add_argument('--second', required=True, help='root[::sub]')
    p.add_argument('--shrink', action='store_true')
    p.add_argument('--crop', type=int, default=8)
    p.add_argument('--device', default='cuda')
    p.add_argument('--out-root', type=Path, required=True)
    args = p.parse_args()
    if len(args.clips) < 2:
        p.error('leave-one-clip-out needs at least two clips')
    if args.out_root.exists():
        p.error(f'{args.out_root} exists')
    stats = {}
    for clip in args.clips:
        gt, e, s = (read_dir(f) for f in (args.gt_root / clip, folder(args.faithful, clip), folder(args.second, clip)))
        if not len(gt) == len(e) == len(s):
            raise ValueError(f'{clip}: {len(gt)} {len(e)} {len(s)}')
        stats[clip] = statistics(gt, e, s, args.crop, args.device)
    weights = {}
    for clip in args.clips:
        rest = {k: sum(stats[o][k] for o in args.clips if o != clip) for k in PAIRS}
        a, b, only = solve(rest)
        if args.shrink:
            a, b = only, np.zeros(BANDS)
        weights[clip] = {'a': a.tolist(), 'b': b.tolist()}
        out = args.out_root / clip
        out.mkdir(parents=True)
        for i, f in enumerate(apply(read_dir(folder(args.faithful, clip)), read_dir(folder(args.second, clip)), a, b, args.device), 1):
            cv2.imwrite(str(out / f'{i:06d}.png'), f)
        print(clip, 'done', flush=True)
    (args.out_root / 'weights.json').write_text(json.dumps(weights, indent=1) + '\n')


if __name__ == '__main__':
    main()
