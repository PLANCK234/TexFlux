"""Mechanical verdict for E6B_PREDICTIONS.md.  usage: e6b_verdict.py AR1_JSON"""
import json
import sys

import numpy as np

d = json.load(open(sys.argv[1]))
lo = np.array(d['band_edges'][:-1])
m = lo >= 0.1 - 1e-9
ei, ea, ex = [], [], []
for v in d['results'].values():
    for s in ('L', 'B', 'OGc'):
        for a in (0.4, 0.6, 0.8):
            r = v[f'{s}_a{a}']
            ei += list(np.array(r['err_iid'])[m]); ea += list(np.array(r['err_ar1'])[m])
            if s != 'B':
                ex += list(np.array(r['energy_explained'])[m])
ei, ea = np.array(ei), np.array(ea)
out = {'n_cells': int(len(ea)),
       'Q1': {'frac_ar1_better': float(np.mean(ea < ei)), 'PASS': bool(np.mean(ea < ei) >= 0.9)},
       'Q2': {'median_err_ar1': float(np.median(ea)), 'median_err_iid': float(np.median(ei)), 'PASS': bool(np.median(ea) <= 0.15)},
       'Q3': {'min_energy_explained_linear': float(np.min(ex)), 'PASS': bool(np.min(ex) >= 0.99)}}
json.dump(out, open(sys.argv[1].replace('.json', '_verdict.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
