"""Is a diffusion VSR model a calibrated posterior sampler? An exchangeability test that needs only two samples and the GT.

If s1, s2 and the ground truth g were three independent draws from the same posterior p(x | LR), then
    E|s1 - g|^2 = E|s2 - g|^2 = E|s1 - s2|^2      (each = 2 * posterior variance)
so the ratio  R = (|s1-g|^2 + |s2-g|^2) / (2 |s1-s2|^2)  is 1 for a calibrated sampler, > 1 when the samples agree with each other more
than with the truth (over-confident / biased: diversity too small), < 1 when they are over-dispersed. R is computed per radial frequency
band (luma, Hann window, same bands as band_analysis.py) and per clip. The two-sample mean then has error
|m - g|^2 = (|s1-g|^2 + |s2-g|^2)/2 - |s1-s2|^2/4, so the gain from averaging is large only when R is close to 1.
Also reports, for the temporal error of s1, the Spearman correlation with the disagreement map and with a texture-only baseline.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.stats import spearmanr

BANDS = 16


def luma(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR).astype(np.float32)
    return 0.114 * img[..., 0] + 0.587 * img[..., 1] + 0.299 * img[..., 2]


def frames(folder):
    return sorted(f for f in Path(folder).iterdir() if f.suffix == '.png')


def pool(x, p=16):
    h, w = (x.shape[0] // p) * p, (x.shape[1] // p) * p
    return x[:h, :w].reshape(h // p, p, w // p, p).mean((1, 3)).ravel()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--gt', type=Path, required=True)
    p.add_argument('--s1', type=Path, required=True)
    p.add_argument('--s2', type=Path, required=True)
    p.add_argument('--reg', type=Path, help='regression output for the texture baseline of the flicker correlation')
    p.add_argument('--clips', nargs='+', default=['000', '011', '015'])
    p.add_argument('--crop', type=int, default=8)
    p.add_argument('--device', default='cuda')
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    c, dev = args.crop, args.device
    total = {k: np.zeros(BANDS) for k in ('s1g', 's2g', 's12')}
    per_clip, flick, dmap, tex = {}, [], [], []
    for clip in args.clips:
        fs = [frames(args.gt / clip), frames(args.s1 / clip), frames(args.s2 / clip)] + ([frames(args.reg / clip)] if args.reg else [])
        n = min(map(len, fs))
        acc = {k: np.zeros(BANDS) for k in total}
        prev = None
        for i in range(n):
            g, s1, s2 = (luma(f[i])[c:-c, c:-c] for f in fs[:3])
            h, w = g.shape
            if i == 0:
                win = torch.hann_window(h, periodic=False, device=dev)[:, None] * torch.hann_window(w, periodic=False, device=dev)
                fy, fx = torch.fft.fftfreq(h, device=dev)[:, None], torch.fft.fftfreq(w, device=dev)[None]
                idx = torch.clamp((torch.sqrt(fy ** 2 + fx ** 2) / 0.5 * BANDS).long(), max=BANDS).flatten()
            F = {k: torch.fft.fft2(torch.from_numpy(v).to(dev) * win) for k, v in (('g', g), ('s1', s1), ('s2', s2))}
            for k, (a, b) in {'s1g': ('s1', 'g'), 's2g': ('s2', 'g'), 's12': ('s1', 's2')}.items():
                e = (F[a] - F[b]).abs().pow(2).flatten().double()
                acc[k] += torch.zeros(BANDS + 1, dtype=torch.float64, device=dev).index_add_(0, idx, e)[:BANDS].cpu().numpy()
            if prev is not None:
                flick.append(pool(np.abs((s1 - prev[0]) - (g - prev[1]))))
                dmap.append(pool(np.abs(s1 - s2)))
                if args.reg:
                    r = luma(fs[3][i])[c:-c, c:-c]
                    gy, gx = np.gradient(cv2.GaussianBlur(r, (0, 0), 1.0))
                    tex.append(pool(np.hypot(gx, gy)))
            prev = (s1, g)
        ratio = (acc['s1g'] + acc['s2g']) / (2 * acc['s12'])
        tot = {k: v.sum() for k, v in acc.items()}
        per_clip[clip] = {'R_all': float((tot['s1g'] + tot['s2g']) / (2 * tot['s12'])), 'R_band': ratio.tolist(),
                          'mean_gain_db': float(10 * np.log10(((tot['s1g'] + tot['s2g']) / 2) / ((tot['s1g'] + tot['s2g']) / 2 - tot['s12'] / 4)))}
        for k in total:
            total[k] += acc[k]
        print(clip, 'R all %.2f' % per_clip[clip]['R_all'], 'averaging gain %.2f dB' % per_clip[clip]['mean_gain_db'], flush=True)
    r_band = (total['s1g'] + total['s2g']) / (2 * total['s12'])
    report = {'band_upper_edges_cycles_per_px': [(i + 1) * 0.5 / BANDS for i in range(BANDS)], 'R_band': r_band.tolist(),
              'R_all': float((total['s1g'].sum() + total['s2g'].sum()) / (2 * total['s12'].sum())), 'per_clip': per_clip,
              'share_of_error_per_band': (total['s1g'] / total['s1g'].sum()).tolist(),
              'flicker_spearman_disagreement': float(spearmanr(np.concatenate(dmap), np.concatenate(flick))[0]),
              'flicker_spearman_texture': float(spearmanr(np.concatenate(tex), np.concatenate(flick))[0]) if tex else None}
    print('R per band', ' '.join(f'{v:5.1f}' for v in r_band))
    print('error share', ' '.join(f'{v:5.2f}' for v in report['share_of_error_per_band']))
    print('R all %.2f | flicker vs disagreement %.3f, vs texture %s' % (report['R_all'], report['flicker_spearman_disagreement'],
                                                                     report['flicker_spearman_texture']))
    if args.out:
        args.out.write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
