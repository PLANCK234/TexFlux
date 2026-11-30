"""Post-hoc transport comparison at equal warp error (same estimator as val_verdict6.py: frontier.gain over a = 0.4/0.6/0.8,
per clip, sign-counted). Methods may come from several stream_eval JSON files with identical clips (e.g. L and B from the
validation-6 run, OGWM and Lanczos from compare_eval.py on the same inputs).
usage: compare_analyse.py OUT_JSON --pair X REF --files A.json B.json ... [--keys lpips part1_psnr_db rho4.0 Ec4.0 Eh4.0]"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'benchmark'))
from frontier import boot, gain  # noqa: E402

SUF = '468'


def per_clip(m, x, ref, key):
    out = {}
    for c in m[ref + '4']['per_clip']:
        wx = np.array([m[x + s]['per_clip'][c]['warp_error'] for s in SUF]); wr = np.array([m[ref + s]['per_clip'][c]['warp_error'] for s in SUF])
        vx = np.array([m[x + s]['per_clip'][c][key] for s in SUF]); vr = np.array([m[ref + s]['per_clip'][c][key] for s in SUF])
        ox, orr = np.argsort(wx), np.argsort(wr)
        out[c] = gain(wx[ox], vx[ox], wr[orr], vr[orr], -1)  # X - ref at equal warp
    return out


def summary(d, better):  # better = -1: lower is better
    v = [x for x in d.values() if x is not None]
    return {'X_better_clips': int(sum(better * x > 0 for x in v)), 'n': len(d), 'no_overlap': len(d) - len(v),
            'mean_X_minus_ref': float(np.mean(v)) if v else None, 'ci95': boot(v) if len(v) > 1 else None}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('out', type=Path); p.add_argument('--files', nargs='+', type=Path, required=True)
    p.add_argument('--pairs', nargs='+', required=True, help='X:REF ...')
    p.add_argument('--keys', nargs='+', default=['lpips', 'part1_psnr_db', 'rho4.0', 'Ec4.0', 'Eh4.0'])
    a = p.parse_args()
    m = {}
    for f in a.files:
        for k, v in json.loads(f.read_text())['methods'].items():
            if k in m:  # same config in two files: must be identical (determinism check)
                same = all(abs(m[k]['per_clip'][c]['lpips'] - v['per_clip'][c]['lpips']) < 1e-6 for c in v['per_clip'])
                if not same:
                    raise SystemExit(f'{k} differs between files')
            m[k] = v
    better = {'lpips': -1, 'part1_psnr_db': 1, 'rho4.0': 1, 'Ec4.0': 1, 'Eh4.0': -1, 'tlp100': -1}
    res = {'means_at_a': {k: {s: m[k]['mean_over_clips'][s] for s in ('lpips', 'part1_psnr_db', 'warp_error', 'tlp100')}
                          for k in m}}
    for pr in a.pairs:
        x, ref = pr.split(':')
        res[pr] = {k: summary(per_clip(m, x, ref, k), better.get(k, 1)) for k in a.keys}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    for pr in a.pairs:
        print(pr, {k: f"{v['X_better_clips']}/{v['n']} ({v['mean_X_minus_ref']:+.4f})" if v['mean_X_minus_ref'] is not None else 'n/a'
                   for k, v in res[pr].items()})


if __name__ == '__main__':
    main()
