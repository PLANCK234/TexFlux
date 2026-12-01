"""Why do 'more accurate' transports have a slightly larger ground-truth temporal error E_temp at equal warp error? (post hoc)

For every scene and transport X, the (warp_raft, metric) points of X and of bilinear plain (L) over a in {0.2,...,0.9} are linearly
interpolated in warp, and the metric difference X - L is averaged over the overlapping warp range (as in frontier.gain).
Hypothesis: the excess E_temp is persistent texture that X keeps and L dissipates, carried along an imperfect flow. Its size should
scale with how much extra texture X keeps that is not ground-truth texture, measured by the drop of the ground-truth correlation rho4.
usage: etemp_analyse.py INDEP_DIR OUT_JSON"""
import json
import sys
from pathlib import Path

import numpy as np

AS = ['2', '4', '6', '8', '9']
TRANSPORTS = ['B', 'BA', 'MC', 'LZ', 'LZl', 'OGc']


def curve(per, name, clip, key):
    pts = [(per[name + a]['per_clip'][clip]['warp_raft'], per[name + a]['per_clip'][clip][key]) for a in AS]
    pts.sort()
    return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])


def equal_warp_gain(per, x, clip, key, n=50):
    wl, ml = curve(per, 'L', clip, key)
    wx, mx = curve(per, x, clip, key)
    lo, hi = max(wl[0], wx[0]), min(wl[-1], wx[-1])
    if hi <= lo:
        return None
    w = np.linspace(lo, hi, n)
    return float(np.mean(np.interp(w, wx, mx) - np.interp(w, wl, ml)))


def load(indep, group):
    per = {}
    for part in 'AB':
        d = json.loads((indep / f'{group}_{part}.json').read_text())
        for name, v in d['methods'].items():
            per.setdefault(name, {'per_clip': {}})['per_clip'].update(v['per_clip'])
    return per


def main():
    indep, out = Path(sys.argv[1]), Path(sys.argv[2])
    res = {}
    for group in ('rdgcvt_hard', 'resrgan_hard'):
        per = load(indep, group)
        clips = sorted(per['L2']['per_clip'])
        rows = []
        for x in TRANSPORTS:
            for c in clips:
                de = equal_warp_gain(per, x, c, 'e_temporal')
                dr = equal_warp_gain(per, x, c, 'rho4.0')
                dl = equal_warp_gain(per, x, c, 'lpips')
                if de is not None and dr is not None:
                    rows.append((x, c, de, dr, dl))
        de = np.array([r[2] for r in rows]); dr = np.array([r[3] for r in rows]); dl = np.array([r[4] for r in rows])
        # least squares de = k * (-dr): excess E_temp per unit of correlation lost, no intercept (both vanish for X = L)
        k = float(np.sum(de * -dr) / np.sum(dr * dr))
        r2 = 1 - float(np.sum((de - k * -dr) ** 2) / np.sum((de - de.mean()) ** 2))
        per_t = {}
        for x in TRANSPORTS:
            sel = [r for r in rows if r[0] == x]
            per_t[x] = {'n': len(sel), 'dE_temp': float(np.mean([r[2] for r in sel])),
                        'drho4': float(np.mean([r[3] for r in sel])), 'dlpips': float(np.mean([r[4] for r in sel])),
                        'scenes_dE_positive': int(sum(r[2] > 0 for r in sel))}
        res[group] = {'n_pairs': len(rows), 'pearson_dE_vs_minus_drho': float(np.corrcoef(de, -dr)[0, 1]),
                      'pearson_dE_vs_minus_dlpips': float(np.corrcoef(de, -dl)[0, 1]),
                      'slope_dE_per_unit_rho_lost': k, 'r2_through_origin': r2,
                      'spearman_transport_means': float(np.corrcoef(
                          np.argsort(np.argsort([per_t[x]['dE_temp'] for x in TRANSPORTS])),
                          np.argsort(np.argsort([-per_t[x]['drho4'] for x in TRANSPORTS])))[0, 1]),
                      'per_transport': per_t}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
