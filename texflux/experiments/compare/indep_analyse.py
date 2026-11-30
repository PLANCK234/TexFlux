"""Analysis of indep_eval.py (post hoc): every transport against bilinear at equal RAFT-GT warp error (frontier.gain over the
five a values, per clip), for LPIPS, DISTS, PSNR, E_temporal, tLPIPS and rho_4; also against the DIS-GT warp error, to see whether
the choice of evaluation flow changes any conclusion. Writes a JSON and the LaTeX table used in the paper.
usage: indep_analyse.py RESULTS/indep OUT_JSON OUT_TEX"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'benchmark'))
from frontier import boot, gain  # noqa: E402

SUF = ('2', '4', '6', '8', '9')
FAM = ('B', 'MC', 'LZ', 'LZl', 'OGc', 'BA')
NAME = {'B': 'BFECC + limiter (ours)', 'MC': 'MacCormack + limiter', 'LZ': 'Lanczos-4', 'LZl': 'Lanczos-4 + limiter',
        'OGc': 'OGWM (DGAF-VSR)', 'BA': 'adaptive BFECC'}
KEYS = {'lpips': -1, 'dists': -1, 'psnr': 1, 'e_temporal': -1, 'tlp100': -1, 'rho4.0': 1}  # +1: higher is better


def load(d, gen):
    m = {}
    for p in sorted(Path(d).glob(f'{gen}_*.json')):
        for k, v in json.loads(p.read_text())['methods'].items():
            m.setdefault(k, {}).update(v['per_clip'])
    return m


def compare(m, x, warp_key, key):
    out = []
    for c in m['L2']:
        wx = np.array([m[x + s][c][warp_key] for s in SUF]); wr = np.array([m['L' + s][c][warp_key] for s in SUF])
        vx = np.array([m[x + s][c][key] for s in SUF]); vr = np.array([m['L' + s][c][key] for s in SUF])
        ox, orr = np.argsort(wx), np.argsort(wr)
        out.append(gain(wx[ox], vx[ox], wr[orr], vr[orr], -1))  # X - L at equal warp
    return out


def summ(g, better):
    v = [x for x in g if x is not None]
    return {'n': len(g), 'no_overlap': len(g) - len(v), 'wins': int(sum(better * x > 0 for x in v)),
            'mean': float(np.mean(v)) if v else None, 'ci95': boot(v) if len(v) > 1 else None}


def main():
    d, oj, ot = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    res = {}
    for gen in ('rdgcvt_hard', 'resrgan_hard'):
        m = load(d, gen)
        if 'L2' not in m:
            continue
        r = {'n_clips': len(m['L2']), 'means_at_a': {k: {kk: float(np.mean([c[kk] for c in m[k].values()])) for kk in
                                                         ('psnr', 'lpips', 'dists', 'warp_raft', 'warp_dis', 'e_temporal', 'tlp100', 'tof', 'rho4.0')}
                                                     for k in m}}
        for wk in ('warp_raft', 'warp_dis'):
            r[wk] = {x: {k: summ(compare(m, x, wk, k), b) for k, b in KEYS.items()} for x in FAM if x + '2' in m}
        # oracle (review 5.5): per scene pick the best fixed transport (uses the ground truth; an upper bound for adaptive
        # selection, not a method). Complementarity = how often each transport is the best, and oracle gain vs always-B.
        orc = {}
        fams = [x for x in FAM if x + '2' in m]
        for k, b in KEYS.items():
            g = {x: compare(m, x, 'warp_raft', k) for x in fams}
            n = len(next(iter(g.values())))
            best = [max(fams, key=lambda x: -1e9 if g[x][i] is None else b * g[x][i]) for i in range(n)]
            oracle = [g[best[i]][i] for i in range(n)]
            orc[k] = {'best_counts': {x: best.count(x) for x in fams},
                      'oracle_mean': float(np.mean([v for v in oracle if v is not None])),
                      'B_mean': float(np.mean([v for v in g['B'] if v is not None]))}
        r['oracle'] = orc
        res[gen] = r
    oj.parent.mkdir(parents=True, exist_ok=True); oj.write_text(json.dumps(res, indent=1))

    def cell(s, scale=1, fmt='{:+.4f}'):
        return '---' if s['mean'] is None else f"{fmt.format(s['mean'] * scale)} ({s['wins']})"
    lines = [r'\begin{table*}[t]\centering\small\setlength{\tabcolsep}{4pt}',
             r'\resizebox{\textwidth}{!}{\begin{tabular}{l|ccccc|ccc}\toprule',
             r' & \multicolumn{5}{c|}{RDG input (20 scenes)} & \multicolumn{3}{c}{official Real-ESRGAN (20 scenes)}\\',
             r'transport vs.\ bilinear & $\Delta$LPIPS$\downarrow$ & $\Delta$DISTS$\downarrow$ & $\Delta$PSNR$\uparrow$ & $\Delta E_{\rm temporal}\downarrow$ & $\Delta\rho_4\uparrow$ & $\Delta$LPIPS$\downarrow$ & $\Delta$PSNR$\uparrow$ & $\Delta E_{\rm temporal}\downarrow$\\\midrule']
    for x in FAM:
        a = res.get('rdgcvt_hard', {}).get('warp_raft', {}).get(x); b = res.get('resrgan_hard', {}).get('warp_raft', {}).get(x)
        if a is None:
            continue
        row = [NAME[x], cell(a['lpips']), cell(a['dists']), cell(a['psnr'], fmt='{:+.3f}'), cell(a['e_temporal'], fmt='{:+.3f}'), cell(a['rho4.0'])]
        row += [cell(b['lpips']), cell(b['psnr'], fmt='{:+.3f}'), cell(b['e_temporal'], fmt='{:+.3f}')] if b else ['---'] * 3
        if x == 'B':
            row[0] = r'\textbf{' + row[0] + '}'
        lines.append(' & '.join(row) + r'\\')
    lines += [r'\bottomrule\end{tabular}}',
              r'\caption{Independent evaluation (post hoc, validation-6 hard scenes): mean difference to bilinear at equal warp error '
              r'measured with RAFT flow on the ground truth ($a\in\{0.2,\dots,0.9\}$ frontiers); in brackets the number of scenes (of 20) '
              r'where the transport is better. $E_{\rm temporal}$ compares motion-compensated residuals with those of the ground truth.}\label{tab:indep}',
              r'\end{table*}']
    ot.write_text('\n'.join(lines) + '\n')
    for gen, r in res.items():
        print(gen, r['n_clips'], 'clips')
        for k, o in r['oracle'].items():
            print('  oracle', k, o)
        for wk in ('warp_raft', 'warp_dis'):
            for x, v in r[wk].items():
                print(' ', wk, x, {k: (round(s['mean'], 4) if s['mean'] is not None else None, s['wins']) for k, s in v.items()})


if __name__ == '__main__':
    main()
