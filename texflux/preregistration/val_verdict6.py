"""Mechanical verdict for VALIDATION_PLAN_6.md (60 clips; threshold >= 37/60, one-sided sign test p ~ 0.046).
Reads val6_{rdg,rrdb,resrgan}_{level}.json (stream_eval.py output), writes val6_verdict.json.
Gains at equal warp use frontier.gain on the three-point (a = 0.4, 0.6, 0.8) curves; no overlap = not a win.
usage: val_verdict6.py RESULTS_DIR"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments' / 'benchmark'))
from frontier import boot, gain  # noqa: E402

NEED, SUF = 37, '468'


def at_equal_warp(m, x, ref, key, sign):
    """per clip: sign * (metric_X - metric_ref) averaged over the overlapping warp range"""
    out = {}
    for c in m[ref + '4']['per_clip']:
        wx = np.array([m[x + s]['per_clip'][c]['warp_error'] for s in SUF]); wr = np.array([m[ref + s]['per_clip'][c]['warp_error'] for s in SUF])
        vx = np.array([m[x + s]['per_clip'][c][key] for s in SUF]); vr = np.array([m[ref + s]['per_clip'][c][key] for s in SUF])
        ox, orr = np.argsort(wx), np.argsort(wr)
        g = gain(wx[ox], vx[ox], wr[orr], vr[orr], -1)  # X - ref
        out[c] = None if g is None else sign * g
    return out


def summarise(d):
    v = [x for x in d.values() if x is not None]
    return {'wins': sum(x > 0 for x in v), 'n': len(d), 'no_overlap': len(d) - len(v), 'mean': float(np.mean(v)) if v else None,
            'ci95': boot(v) if len(v) > 1 else None}


def main():
    res = Path(sys.argv[1])
    load = lambda g, L: json.loads((res / f'val6_{g}_{L}.json').read_text())['methods']  # noqa: E731
    H = {}

    def test(name, desc, cells):
        per = {}
        for g, L, x, key, sign in cells:
            s = summarise(at_equal_warp(load(g, L), x, 'L', key, sign)); s['pass'] = s['wins'] >= NEED
            per[f'{g}_{L}'] = s
        H[name] = {'description': desc, 'cells': per, 'PASS': all(v['pass'] for v in per.values())}
    lv = ('mild', 'hard', 'unseen')
    test('H1', 'RDG input: B has lower LPIPS than L at equal warp, every level', [('rdg', L, 'B', 'lpips', -1) for L in lv])
    test('H2', 'RDG input: B has lower PSNR than L at equal warp (predicted cost), every level',
         [('rdg', L, 'B', 'part1_psnr_db', -1) for L in lv])
    test('H3', 'RDG input: B has LOWER correlation with the ground-truth high band (sigma 4) than L at equal warp '
               '(predicted: texture truthfulness does not improve), every level', [('rdg', L, 'B', 'rho4.0', -1) for L in lv])
    test('H4', 'fine-tuned Real-ESRGAN input: B has lower LPIPS than L at equal warp, mild and hard',
         [('rrdb', L, 'B', 'lpips', -1) for L in ('mild', 'hard')])
    test('H5', 'official Real-ESRGAN input: B has lower LPIPS than L at equal warp, mild and hard',
         [('resrgan', L, 'B', 'lpips', -1) for L in ('mild', 'hard')])
    rep = {}
    for L in lv:
        m = load('rdg', L)
        rep[L] = {f'{x}_{k}': summarise(at_equal_warp(m, x, 'L', k, +1))
                  for x in ('B', 'BC', 'CE') for k in ('lpips', 'part1_psnr_db', 'Ec4.0', 'Eh4.0', 'rho4.0', 'Ec1.5', 'Eh1.5')}
    out = {'threshold': f'>= {NEED}/60', 'hypotheses': H, 'report_signed_as_X_minus_L': rep}
    (res / 'val6_verdict.json').write_text(json.dumps(out, indent=1))
    for k, v in H.items():
        print(k, 'PASS' if v['PASS'] else 'FAIL', {c: f"{s['wins']}/{s['n']}" for c, s in v['cells'].items()})


if __name__ == '__main__':
    main()
