"""Multi-source band-wise fusion statistics: several second sources at once, and weights fitted on another degradation level.

For every level, clip and band the cross-spectra of [sources..., GT] are accumulated (same windowed luma statistics as band_analysis.py).
Weights are always fitted on the clips that are not tested; the fitting level may differ from the test level ("transfer"). Gains are dB of
windowed-luma error relative to the first source, summed over the three held-out clips. No images are written.
"""
import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'vsr_reproduction'))
from benchmark import read_dir  # noqa: E402

from band_analysis import BANDS, ring_index, spectrum  # noqa: E402


def clip_stats(root, level, clip, sources, gt_root, crop, device):
    """Array (BANDS, n + 1, n + 1) of Re sum X_i conj X_j; the last index is the GT."""
    folders = [Path(root) / s.format(level=level) / clip / sub for s, sub in sources]
    frames = [read_dir(f) for f in folders] + [read_dir(Path(gt_root) / clip)]
    if len({len(f) for f in frames}) != 1:
        raise ValueError([len(f) for f in frames])
    h, w = frames[0][0].shape[0] - 2 * crop, frames[0][0].shape[1] - 2 * crop
    window = torch.hann_window(h, periodic=False, device=device)[:, None] * torch.hann_window(w, periodic=False, device=device)
    idx = ring_index(h, w, device)
    n = len(frames)
    acc = np.zeros((BANDS, n, n))
    for group in zip(*frames):
        f = [spectrum(x, window, crop, device).flatten() for x in group]
        for i in range(n):
            for j in range(i, n):
                v = torch.zeros(BANDS + 1, dtype=torch.float64, device=device)
                v.index_add_(0, idx, (f[i] * f[j].conj()).real.double())
                acc[:, i, j] += v[:BANDS].cpu().numpy()
                acc[:, j, i] = acc[:, i, j]
    return acc


def fit(acc, use):
    sub = acc[:, use][:, :, use]
    rhs = acc[:, use, -1]
    return np.stack([np.linalg.lstsq(sub[b], rhs[b], rcond=None)[0] for b in range(BANDS)])


def error(acc, use, w):
    sub = acc[:, use][:, :, use]
    return float((acc[:, -1, -1] - 2 * (w * acc[:, use, -1]).sum(1) + np.einsum('bi,bij,bj->b', w, sub, w)).sum())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', required=True, help='Holds <source folder>/<clip>/[sub]')
    p.add_argument('--gt-root', required=True)
    p.add_argument('--levels', nargs='+', required=True)
    p.add_argument('--clips', nargs='+', required=True)
    p.add_argument('--source', action='append', required=True, help='NAME=folder_with_{level}[::sub]; the first is the reference')
    p.add_argument('--crop', type=int, default=8)
    p.add_argument('--device', default='cpu')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    names, sources = [], []
    for s in args.source:
        name, spec = s.split('=', 1)
        folder, _, sub = spec.partition('::')
        names.append(name)
        sources.append((folder, sub))
    st = {}
    for level in args.levels:
        for c in args.clips:
            st[level, c] = clip_stats(args.root, level, c, sources, args.gt_root, args.crop, args.device)
            print(level, c, 'statistics done', flush=True)
    report = {'sources': names, 'rows': []}
    subsets = [(0,)] + [(0,) + s for k in range(1, len(names)) for s in combinations(range(1, len(names)), k)]
    for test in args.levels:
        for train in args.levels:
            for use in subsets:
                use = list(use)
                num = den = 0.0
                for c in args.clips:
                    w = fit(sum(st[train, o] for o in args.clips if o != c), use)
                    num += error(st[test, c], use, w)
                    den += error(st[test, c], [0], np.ones((BANDS, 1)))
                row = {'fit': train, 'test': test, 'sources': [names[i] for i in use], 'gain_db': 10 * np.log10(den / num)}
                report['rows'].append(row)
                print(f"fit {train:5s} test {test:5s} {'+'.join(row['sources']):34s} {row['gain_db']:+.3f} dB", flush=True)
    args.out.write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
