"""Mechanical verdict for VALIDATION_PLAN_5.md. Reads val5_{rdg,rrdb}_{mild,hard,unseen}.json, writes val5_verdict.json.
A clip counts as a win when the frontier gain (frontier.py) is strictly positive (LPIPS) / strictly negative (PSNR cost);
no warp overlap counts as not a win. Threshold: >= 20 of 30 clips (one-sided sign test p ~ 0.049).
usage: val_verdict5.py RESULTS_DIR
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments' / 'benchmark'))
from frontier import analyse  # noqa: E402

LEVELS = ('mild', 'hard', 'unseen')
NEED = 20


def fam(res, gen, level, ref, x):
    ev = json.loads((res / f'val5_{gen}_{level}.json').read_text())
    return analyse(ev, ref, [x], ['4', '6', '8'])[x]


def count(row, key, sign):
    return sum(1 for c in row['clips'].values() if c[key] is not None and sign * c[key] > 0)


def main():
    res = Path(sys.argv[1])
    out = {'threshold': f'>= {NEED}/30 clips', 'hypotheses': {}}

    def test(name, gen, levels, ref, x, key, sign, desc):
        per = {}
        for L in levels:
            row = fam(res, gen, L, ref, x)
            n = count(row, key, sign)
            per[L] = {'wins': n, 'n': row['n_clips'], 'mean': row['FG_mean' if key == 'FG_lpips' else 'PG_mean'],
                      'ci95': row['FG_ci95' if key == 'FG_lpips' else 'PG_ci95'], 'no_overlap': row['no_overlap'], 'pass': n >= NEED}
        out['hypotheses'][name] = {'description': desc, 'levels': per, 'PASS': all(v['pass'] for v in per.values())}

    test('H1', 'rdg', LEVELS, 'L', 'BC', 'FG_lpips', +1,
         'BFECC+limiter, cubic (BC) has lower LPIPS than bilinear plain (L) at equal warp, every level (RDG input)')
    test('H1b', 'rdg', LEVELS, 'L', 'B', 'FG_lpips', +1,
         'BFECC+limiter, bilinear (B) has lower LPIPS than L at equal warp, every level (RDG input)')
    test('H2', 'rdg', LEVELS, 'L', 'BC', 'PG_psnr', -1,
         'predicted cost: BC has LOWER PSNR than L at equal warp, every level (RDG input)')
    test('H3', 'rdg', LEVELS, 'C', 'CE', 'PG_psnr', -1,
         'energy correction lowers fidelity: CE has lower PSNR than C (same transport) at equal warp, every level')
    test('H4', 'rrdb', ('mild', 'hard'), 'L', 'BC', 'FG_lpips', +1,
         'generality: BC beats L in LPIPS at equal warp on a second generator (fine-tuned Real-ESRGAN), mild and hard')
    # report-only comparisons
    rep = {}
    for gen, fams in (('rdg', ['C', 'B', 'BC', 'Bn', 'CE', 'BE']), ('rrdb', ['B', 'BC', 'CE'])):
        for L in LEVELS:
            ev = json.loads((res / f'val5_{gen}_{L}.json').read_text())
            a = analyse(ev, 'L', fams, ['4', '6', '8'])
            rep[f'{gen}_{L}'] = {f: {k: a[f][k] for k in ('FG_mean', 'FG_ci95', 'FG_wins', 'PG_mean', 'PG_ci95', 'PG_wins', 'no_overlap')}
                                 for f in fams if f in a}
            rep[f'{gen}_{L}']['_points'] = {f: a[f]['points'] for f in fams if f in a}
            rep[f'{gen}_{L}']['_points']['L'] = a['_ref_points']
    out['report'] = rep
    (res / 'val5_verdict.json').write_text(json.dumps(out, indent=1))
    for k, v in out['hypotheses'].items():
        print(k, 'PASS' if v['PASS'] else 'FAIL', {L: f"{x['wins']}/{x['n']} mean {x['mean']:+.4f}" for L, x in v['levels'].items()})


if __name__ == '__main__':
    main()
