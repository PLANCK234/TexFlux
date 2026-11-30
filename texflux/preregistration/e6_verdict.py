"""Mechanical verdict for E6_PREDICTIONS.md.  usage: e6_verdict.py E6_JSON"""
import json
import sys

import numpy as np

d = json.load(open(sys.argv[1]))
lo = np.array(d['band_edges_cyc_per_px'][:-1])
V = d['results']
AS = (0.4, 0.6, 0.8)
P = {}


def re(g):
    return np.array([z[0] for z in g])


def check(name, ok, detail):
    P[name] = {'PASS': bool(ok), 'detail': detail}


# P1
worst_g, worst_i = 0.0, 0.0
for v in V.values():
    for s in ('L', 'C', 'LZ', 'OGc'):
        for a in AS:
            r = v[f'{s}_a{a}']
            worst_g = max(worst_g, max(r['absdiff']))
            worst_i = max(worst_i, max(abs(m / l - 1) for m, l in zip(r['inc_meas'], r['inc_linear'])))
check('P1', worst_g <= 0.01 and worst_i <= 0.02, {'max_absdiff': worst_g, 'max_inc_rel': worst_i})
# P2
worst = max(max(v[f'{s}_a{a}']['absdiff']) for v in V.values() for s in ('B', 'BC') for a in AS)
check('P2', worst <= 0.05, {'max_absdiff': worst})
# P2b
m = lo >= 0.1 - 1e-9
viol = [(vn, a, float((re(v[f'B_a{a}']['G_meas']) - re(v[f'L_a{a}']['G_meas']))[m].min())) for vn, v in V.items() for a in AS]
check('P2b', all(x[2] > 0 for x in viol), {'min_ReGB_minus_ReGL': viol})
# P3
h = lo >= 0.25 - 1e-9
rho_min = min(float(np.array(v['input']['rho1'])[h].min()) for v in V.values())
ratio = [(vn, s, float((np.array(v[f'{s}_a0.8']['inc_meas']) / np.array(v[f'{s}_a0.8']['inc_iid']))[h].min()))
         for vn, v in V.items() for s in ('L', 'B')]
check('P3', rho_min > 0 and all(x[2] > 1 for x in ratio), {'min_rho1': rho_min, 'min_meas_over_iid': ratio})
# P4
det, ok = [], True
for vn, v in V.items():
    for a in (0.6, 0.8):
        dl = (re(v[f'DIS_L_a{a}']['G_meas']) - re(v[f'L_a{a}']['G_meas']))[h].max()
        db = (re(v[f'DIS_B_a{a}']['G_meas']) - re(v[f'B_a{a}']['G_meas']))[h].max()
        adv = (re(v[f'DIS_B_a{a}']['G_meas']) - re(v[f'DIS_L_a{a}']['G_meas']))[h].min()
        ok &= dl < 0 and db < 0 and adv > 0
        det.append({'v': vn, 'a': a, 'max_DIS_minus_exact_L': float(dl), 'max_DIS_minus_exact_B': float(db), 'min_DIS_B_minus_L': float(adv)})
check('P4', ok, det)
json.dump(P, open(sys.argv[1].replace('.json', '_verdict.json'), 'w'), indent=1)
for k, v in P.items():
    print(k, 'PASS' if v['PASS'] else 'FAIL', json.dumps(v['detail'])[:300])
