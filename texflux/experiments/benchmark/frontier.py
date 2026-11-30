"""Frontier comparison of propagation schemes swept over the recursion weight a.

For one clip, a scheme X gives points (warp_a, m_a) for a in its sweep. Both X and the reference R are linearly interpolated
as functions of warp; the gain is averaged over the overlapping warp interval (50 points):
    LPIPS gain  FG = mean_w [ LPIPS_R(w) - LPIPS_X(w) ]     (> 0: X has lower LPIPS at equal warp)
    PSNR  gain  PG = mean_w [ PSNR_X(w)  - PSNR_R(w)  ]     (> 0: X has higher PSNR at equal warp)
No overlap -> None (counted as not better). Clip-level statistics; paired percentile bootstrap over clips for the mean.
usage: frontier.py EVAL.json [EVAL2.json ...] --ref L --families B BC C ... [--suffixes 4 6 8] [--out OUT.json]
"""
import argparse
import json
from pathlib import Path

import numpy as np

KEYS = {'lpips': 'lpips', 'psnr': 'part1_psnr_db', 'warp': 'warp_error', 'ssim': 'part1_ssim'}


def curve(per_clip, names, clip, key):
    pts = sorted((per_clip[n][clip]['warp_error'], per_clip[n][clip][KEYS[key]]) for n in names)
    return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])


def gain(wx, mx, wr, mr, sign):
    lo, hi = max(wx.min(), wr.min()), min(wx.max(), wr.max())
    if not hi > lo:
        return None
    g = np.linspace(lo, hi, 50)
    return float(np.mean(sign * (np.interp(g, wr, mr) - np.interp(g, wx, mx))))


def boot(v, n=10000, seed=0):
    v = np.asarray(v, float)
    rng = np.random.default_rng(seed)
    m = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def analyse(ev, ref, families, suffixes):
    meth = ev['methods']
    per_clip = {k: v['per_clip'] for k, v in meth.items()}
    clips = sorted(next(iter(per_clip.values())).keys())
    rnames = [ref + s for s in suffixes]
    out = {}
    for fam in families:
        xnames = [fam + s for s in suffixes]
        if not all(n in per_clip for n in xnames + rnames):
            continue
        row = {'clips': {}}
        for c in clips:
            wx, lx = curve(per_clip, xnames, c, 'lpips'); wr, lr = curve(per_clip, rnames, c, 'lpips')
            _, px = curve(per_clip, xnames, c, 'psnr'); _, pr = curve(per_clip, rnames, c, 'psnr')
            row['clips'][c] = {'FG_lpips': gain(wx, lx, wr, lr, +1), 'PG_psnr': gain(wx, px, wr, pr, -1),
                               'warp_range_x': [float(wx.min()), float(wx.max())], 'warp_range_ref': [float(wr.min()), float(wr.max())]}
        fg = [v['FG_lpips'] for v in row['clips'].values()]
        pg = [v['PG_psnr'] for v in row['clips'].values()]
        row['n_clips'] = len(clips)
        row['FG_wins'] = sum(1 for v in fg if v is not None and v > 0)
        row['PG_wins'] = sum(1 for v in pg if v is not None and v > 0)
        row['PG_losses'] = sum(1 for v in pg if v is not None and v < 0)
        row['no_overlap'] = sum(1 for v in fg if v is None)
        fgv = [v for v in fg if v is not None]; pgv = [v for v in pg if v is not None]
        row['FG_mean'] = float(np.mean(fgv)) if fgv else None
        row['PG_mean'] = float(np.mean(pgv)) if pgv else None
        row['FG_ci95'] = boot(fgv) if len(fgv) > 1 else None
        row['PG_ci95'] = boot(pgv) if len(pgv) > 1 else None
        # mean-over-clips points for plotting
        row['points'] = {n: {k: meth[n]['mean_over_clips'][KEYS[k]] for k in KEYS} for n in xnames}
        out[fam] = row
    out['_ref_points'] = {n: {k: meth[n]['mean_over_clips'][KEYS[k]] for k in KEYS} for n in rnames}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('evals', nargs='+', type=Path)
    p.add_argument('--ref', required=True)
    p.add_argument('--families', nargs='+', required=True)
    p.add_argument('--suffixes', nargs='+', default=['4', '6', '8'])
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    res = {}
    for e in args.evals:
        r = analyse(json.loads(e.read_text()), args.ref, args.families, args.suffixes)
        res[e.stem] = r
        for fam, row in r.items():
            if fam.startswith('_'):
                continue
            print(f"{e.stem:22s} {fam:4s} vs {args.ref}: LPIPS@warp gain {row['FG_mean']:+.4f} wins {row['FG_wins']}/{row['n_clips']}"
                  f"  PSNR@warp gain {row['PG_mean']:+.3f} wins {row['PG_wins']}/{row['n_clips']}  no-overlap {row['no_overlap']}")
    if args.out:
        args.out.write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
