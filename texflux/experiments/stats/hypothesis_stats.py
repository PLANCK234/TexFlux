"""Effect sizes and multiplicity for the pre-registered validations 5 and 6 (review item 4.7).

For every hypothesis cell: wins/n, exact one-sided sign-test p (H0: P(win) = 1/2; ties and no-overlap count as non-wins),
Holm-adjusted p within each round, mean, median, IQR and SD of the per-clip gain, Cohen's d_z = mean/SD, and a percentile
bootstrap 95% CI of the mean (10,000 resamples, seed 0). The per-clip gains are recomputed with the same estimators the
verdict scripts used (frontier.analyse for round 5, val_verdict6.at_equal_warp for round 6). Sign: positive = predicted direction.
usage: hypothesis_stats.py RESULTS_DIR OUT_JSON
"""
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'experiments' / 'benchmark')); sys.path.insert(0, str(R / 'preregistration'))
from frontier import analyse  # noqa: E402
from val_verdict6 import at_equal_warp  # noqa: E402


def sign_p(k, n):
    return sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n


def describe(g):
    v = np.array([x for x in g if x is not None], float)
    rng = np.random.default_rng(0)
    bs = rng.choice(v, (10000, len(v))).mean(1)
    q1, q3 = np.percentile(v, [25, 75])
    return {'n_valid': len(v), 'mean': float(v.mean()), 'median': float(np.median(v)), 'iqr': [float(q1), float(q3)],
            'sd': float(v.std(ddof=1)), 'cohen_dz': float(v.mean() / v.std(ddof=1)), 'ci95': [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}


def holm(cells):
    order = sorted(cells, key=lambda c: c['p'])
    m, run = len(order), 0.0
    for i, c in enumerate(order):
        run = max(run, min(1.0, (m - i) * c['p'])); c['p_holm'] = run


def main():
    res, out = Path(sys.argv[1]), Path(sys.argv[2])
    report = {}
    # round 5 (n = 30)
    cells = []
    spec5 = [('H1', 'rdg', ('mild', 'hard', 'unseen'), 'L', 'BC', 'FG_lpips', +1), ('H1b', 'rdg', ('mild', 'hard', 'unseen'), 'L', 'B', 'FG_lpips', +1),
             ('H2', 'rdg', ('mild', 'hard', 'unseen'), 'L', 'BC', 'PG_psnr', -1), ('H3', 'rdg', ('mild', 'hard', 'unseen'), 'C', 'CE', 'PG_psnr', -1),
             ('H4', 'rrdb', ('mild', 'hard'), 'L', 'BC', 'FG_lpips', +1)]
    for h, gen, levels, ref, x, key, sign in spec5:
        for L in levels:
            ev = json.loads((res / 'val5' / f'val5_{gen}_{L}.json').read_text())
            row = analyse(ev, ref, [x], ['4', '6', '8'])[x]
            g = [None if c[key] is None else sign * c[key] for c in row['clips'].values()]
            k, n = sum(1 for v in g if v is not None and v > 0), len(g)
            cells.append({'round': 5, 'hypothesis': h, 'cell': f'{gen}_{L}', 'wins': k, 'n': n, 'p': sign_p(k, n), **describe(g)})
    holm(cells); report['round5'] = cells
    # round 6 (n = 60)
    cells = []
    spec6 = [('H1', 'rdg', ('mild', 'hard', 'unseen'), 'B', 'lpips', -1), ('H2', 'rdg', ('mild', 'hard', 'unseen'), 'B', 'part1_psnr_db', -1),
             ('H3', 'rdg', ('mild', 'hard', 'unseen'), 'B', 'rho4.0', -1), ('H4', 'rrdb', ('mild', 'hard'), 'B', 'lpips', -1),
             ('H5', 'resrgan', ('mild', 'hard'), 'B', 'lpips', -1)]
    for h, gen, levels, x, key, sign in spec6:
        for L in levels:
            m = json.loads((res / 'val6' / f'val6_{gen}_{L}.json').read_text())['methods']
            g = list(at_equal_warp(m, x, 'L', key, sign).values())
            k, n = sum(1 for v in g if v is not None and v > 0), len(g)
            cells.append({'round': 6, 'hypothesis': h, 'cell': f'{gen}_{L}', 'wins': k, 'n': n, 'p': sign_p(k, n), **describe(g)})
    holm(cells); report['round6'] = cells
    out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(report, indent=1))
    for r in ('round5', 'round6'):
        for c in report[r]:
            print(r, c['hypothesis'], c['cell'], f"{c['wins']}/{c['n']}", f"p={c['p']:.1e} holm={c['p_holm']:.1e}",
                  f"mean={c['mean']:+.4f} med={c['median']:+.4f} dz={c['cohen_dz']:.2f}", 'CI', [round(x, 4) for x in c['ci95']])


if __name__ == '__main__':
    main()
