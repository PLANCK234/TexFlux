"""Which frequencies of a generative output agree with the ground truth? (Fourier ring statistics on luma)

Per radial band (cycles per HR pixel, LR Nyquist = 0.125), accumulated over frames with a Hann window:
  frc           Re sum(M conj G) / sqrt(sum|M|^2 sum|G|^2)   1 = same phase and structure as the GT, 0 = unrelated
  energy_ratio  sum|M|^2 / sum|G|^2                          <1 over-smooth, >1 over-sharp/noisy
Linear fusion bound: G ~ a E + b S per band, least squares, with E the faithful video and S the generative one:
  err_e     sum|G-E|^2            error of E itself
  err_a     best real scale of E alone (pure shrinkage, no S)
  err_ab    best a, b
Relative to err_e, "err_a" is what re-scaling EDVR gives and "err_ab - err_a" is what S adds. Fitted on the same frames these are
oracles (an upper bound for every linear band-wise fusion); ``loco`` fits on the other clips and is the honest number. PSNR is of
windowed luma, so only compare values within this file.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'vsr_reproduction'))
from benchmark import read_dir  # noqa: E402

BANDS = 16
PAIRS = ['gg', 'ee', 'ss', 'eg', 'sg', 'es']


def spectrum(frame, window, crop, device):
    x = torch.from_numpy(frame[crop:-crop, crop:-crop].astype(np.float32)).to(device)
    y = 0.114 * x[..., 0] + 0.587 * x[..., 1] + 0.299 * x[..., 2]
    return torch.fft.fft2((y - y.mean()) * window)


def ring_index(h, w, device):
    fy, fx = torch.fft.fftfreq(h, device=device)[:, None], torch.fft.fftfreq(w, device=device)[None]
    r = torch.sqrt(fy ** 2 + fx ** 2)
    idx = torch.clamp((r / 0.5 * BANDS).long(), max=BANDS)  # last index = corners beyond 0.5, dropped
    return idx.flatten()


def ring_sum(a, b, idx):
    return torch.zeros(BANDS + 1, dtype=torch.float64, device=idx.device).index_add_(0, idx, (a * b.conj()).real.double().flatten())


def solve(st):
    """Least-squares a, b per band from accumulated statistics (dict of arrays)."""
    det = st['ee'] * st['ss'] - st['es'] ** 2
    det = np.where(np.abs(det) < 1e-12, np.inf, det)
    a = (st['eg'] * st['ss'] - st['sg'] * st['es']) / det
    b = (st['sg'] * st['ee'] - st['eg'] * st['es']) / det
    return a, b, st['eg'] / st['ee']


def error(st, a, b):
    return st['gg'] + a * a * st['ee'] + b * b * st['ss'] - 2 * a * st['eg'] - 2 * b * st['sg'] + 2 * a * b * st['es']


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--gt-root', type=Path, required=True)
    p.add_argument('--clips', nargs='+', required=True)
    p.add_argument('--faithful', required=True, help='NAME=root[::sub]')
    p.add_argument('--method', action='append', required=True, help='NAME=root[::sub]; each is also tried as S')
    p.add_argument('--max-frames', type=int)
    p.add_argument('--step', type=int, default=1, help='Use every n-th frame')
    p.add_argument('--crop', type=int, default=8)
    p.add_argument('--device', default='cuda')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error(f'{args.out} exists')

    def folder(item, clip):
        name, root = item.split('=', 1)
        root, _, sub = root.partition('::')
        return name, Path(root) / clip / sub

    stats = {}  # [method][clip] -> dict of band sums
    for clip in args.clips:
        gt = read_dir(args.gt_root / clip)[:args.max_frames][::args.step]
        _, ef = folder(args.faithful, clip)
        e_frames = read_dir(ef)[:args.max_frames][::args.step]
        for item in args.method:
            name, mf = folder(item, clip)
            m_frames = read_dir(mf)[:args.max_frames][::args.step]
            if not len(gt) == len(e_frames) == len(m_frames):
                raise ValueError(f'{clip} {name}: {len(gt)} GT, {len(e_frames)} E, {len(m_frames)} S frames')
            h, w = gt[0].shape[0] - 2 * args.crop, gt[0].shape[1] - 2 * args.crop
            window = torch.hann_window(h, periodic=False, device=args.device)[:, None] * torch.hann_window(w, periodic=False, device=args.device)
            idx = ring_index(h, w, args.device)
            acc = {k: torch.zeros(BANDS + 1, dtype=torch.float64, device=args.device) for k in PAIRS}
            for g, e, s in zip(gt, e_frames, m_frames):
                fg, fe, fs = (spectrum(f, window, args.crop, args.device) for f in (g, e, s))
                for k, (x, y) in {'gg': (fg, fg), 'ee': (fe, fe), 'ss': (fs, fs), 'eg': (fe, fg), 'sg': (fs, fg), 'es': (fe, fs)}.items():
                    acc[k] += ring_sum(x, y, idx)
            stats.setdefault(name, {})[clip] = {k: v[:BANDS].cpu().numpy() for k, v in acc.items()}
            print(clip, name, 'done', flush=True)

    report = {'band_upper_edges_cycles_per_px': [(i + 1) * 0.5 / BANDS for i in range(BANDS)], 'clips': args.clips,
              'faithful': args.faithful, 'methods': {}}
    for name, per in stats.items():
        tot = {k: sum(per[c][k] for c in args.clips) for k in PAIRS}
        a, b, a_only = solve(tot)
        row = {'frc': (tot['sg'] / np.sqrt(tot['ss'] * tot['gg'])).tolist(), 'energy_ratio': (tot['ss'] / tot['gg']).tolist(),
               'frc_faithful': (tot['eg'] / np.sqrt(tot['ee'] * tot['gg'])).tolist(),
               'a': a.tolist(), 'b': b.tolist(), 'err_e': error(tot, 1, 0).tolist(), 'err_a': error(tot, a_only, 0).tolist(),
               'err_ab': error(tot, a, b).tolist()}
        loco_a, loco_ab, loco_e = 0.0, 0.0, 0.0
        for c in args.clips:
            rest = {k: sum(per[o][k] for o in args.clips if o != c) for k in PAIRS} if len(args.clips) > 1 else per[c]
            fa, fb, fo = solve(rest)
            loco_e += error(per[c], 1, 0).sum()
            loco_a += error(per[c], fo, 0).sum()
            loco_ab += error(per[c], fa, fb).sum()
        gain = lambda e: float(10 * np.log10(loco_e / e))  # noqa: E731
        base = float(error(tot, 1, 0).sum())
        row['oracle_gain_db'] = {'scale_only': float(10 * np.log10(base / error(tot, a_only, 0).sum())),
                                 'scale_plus_s': float(10 * np.log10(base / error(tot, a, b).sum()))}
        row['loco_gain_db'] = {'scale_only': gain(loco_a), 'scale_plus_s': gain(loco_ab)}
        report['methods'][name] = row
        print(f"{name:16s} oracle dB: scale {row['oracle_gain_db']['scale_only']:+.3f}, +S {row['oracle_gain_db']['scale_plus_s']:+.3f} | "
              f"leave-one-clip-out: scale {row['loco_gain_db']['scale_only']:+.3f}, +S {row['loco_gain_db']['scale_plus_s']:+.3f}")
        print('   FRC     ', ' '.join(f'{v:5.2f}' for v in row['frc']))
        print('   energy  ', ' '.join(f'{v:5.2f}' for v in row['energy_ratio']))
        print('   b       ', ' '.join(f'{v:5.2f}' for v in row['b']), flush=True)
    args.out.write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
