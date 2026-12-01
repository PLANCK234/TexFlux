"""Convert TexFlux result JSONs into the compact data files the website reads (public/data/*.json).

Every output carries `source` (repo-relative paths) and the git blob hash of each source file at extraction time, so a
number on the site can be traced back to the experiment artifact. Nothing is recomputed except plain means / medians of
values that are already in the result files; missing values stay null (never filled in).

usage: python extract_data.py [OUT_DIR]   (default: website/public/data)
"""
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RES = REPO / 'texflux' / 'results'
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / 'website' / 'public' / 'data'


def load(rel):
    return json.loads((REPO / rel).read_text(encoding='utf-8'))


def blob(rel):
    """git hash-object of the file (identical to the blob id git stores for it)."""
    try:
        return subprocess.run(['git', 'hash-object', str(REPO / rel)], capture_output=True, text=True, check=True,
                              cwd=REPO).stdout.strip()
    except Exception:
        data = (REPO / rel).read_bytes()
        return hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()


def clean(x):
    if isinstance(x, float):
        return None if not math.isfinite(x) else float(f'{x:.12g}')
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    return x


def write(name, payload, sources):
    payload = {'source': [{'path': s, 'blob': blob(s)} for s in sources], **payload}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(clean(payload), separators=(',', ':')), encoding='utf-8')
    print(f'{name:24s} {(OUT / name).stat().st_size / 1024:8.1f} KiB')


# ------------------------------------------------------------------ E7 / E7b convergence
def convergence():
    s1 = 'texflux/results/theory/convergence_order.json'; s2 = 'texflux/results/theory/moments.json'
    c, m = load(s1), load(s2)
    e7 = {'N': c['N'], 'cfl': c['cfl'], 'steps': c['steps'], 'errors': c['errors'], 'orders': c['orders']}
    e7b = {'N': m['N'], 'moments': m['moments'], 'max_gain': m['max_gain'],
           'conv': {k: v for k, v in m['conv'].items() if k.endswith('@c=0.375')}}
    write('convergence.json', {'experiment': 'E7/E7b', 'e7': e7, 'e7b': e7b}, [s1, s2])


# ------------------------------------------------------------------ E1 frequency responses (measured cv2.remap vs closed form)
def e1():
    s = 'texflux/results/synthetic/E1.json'; d = load(s)
    rows = [{k: r[k] for k in ('d', 'period', 'kind', 'scheme', 'N', 'amp', 'amp_theory', 'phase', 'phase_theory')}
            for r in d['rows']]
    write('e1.json', {'experiment': 'E1', 'note': d.get('note'), 'rows': rows, 'omega': d['omega_grid'],
                      'curves': d['curves'], 'max_abs_amp_error': d['max_abs_amp_error_theory_vs_measured'],
                      'steady_state': d['steady_state'], 'max_abs_steady_error': d['max_abs_steady_error']}, [s])


# ------------------------------------------------------------------ E6 / E6b steady state on a real generator
def e6():
    s = 'texflux/results/longseq/E6.json'; s2 = 'texflux/results/longseq/E6_verdict.json'; s3 = 'texflux/results/longseq/E6b_ar1.json'
    d = load(s)
    out = {'T': d['T'], 'warm': d['warm'], 'band_edges': d['band_edges_cyc_per_px'], 'velocities': d['velocities'], 'v': {}}
    for v, r in d['results'].items():
        out['v'][v] = {'input': r['input'],
                       'cells': {k: {kk: vv for kk, vv in c.items() if kk != 'transient_high_band'}
                                 for k, c in r.items() if k != 'input'}}
    try:
        out['verdict'] = load(s2)
    except Exception:
        out['verdict'] = None
    try:
        b = load(s3); out['e6b_keys'] = list(b.keys())[:20]
    except Exception:
        pass
    write('e6.json', {'experiment': 'E6', **out}, [s, s2])


# ------------------------------------------------------------------ E8 benefit and oracle
def e8():
    s = 'texflux/results/longseq/E8_benefit.json'; d = load(s)
    out = {'a_grid': d['a_grid'], 'band_edges': d['band_edges'], 'v': {}}
    for v, r in d['results'].items():
        out['v'][v] = {k: r[k] for k in ('psnr_fixed_a', 'psnr_oracle_per_freq', 'psnr_plugin_per_freq', 'psnr_no_propagation',
                                         'pred_vs_meas_rel_err_total')}
        out['v'][v]['band'] = {b: {k: x for k, x in bd.items() if k not in ('meas', 'pred')} for b, bd in r['band'].items()}
    write('e8.json', {'experiment': 'E8', **out}, [s])


# ------------------------------------------------------------------ E9 out-of-sample prediction
def e9():
    s = 'texflux/results/longseq/E9_oos.json'; d = load(s)
    cols = ['v', 'scheme', 'a', 'split', 'model', 'band', 'err_V', 'err_Etime']
    write('e9.json', {'experiment': 'E9', 'band_edges': d['band_edges'], 'summary': d['summary'], 'columns': cols,
                      'cells': [[c[k] for k in cols] for c in d['cells']]}, [s])


# ------------------------------------------------------------------ pre-registered validation statistics
def stats():
    s = 'texflux/results/stats/hypothesis_stats.json'; s2 = 'texflux/results/val6/val6_verdict.json'
    write('stats.json', {'experiment': 'val5/val6', 'stats': load(s), 'verdict6': load(s2)}, [s, s2])


# ------------------------------------------------------------------ independent evaluation (Table 2 and frontier deltas)
def indep():
    s = 'texflux/results/indep/analysis.json'
    write('indep.json', {'experiment': 'independent evaluation (post hoc)', 'analysis': load(s)}, [s])


# ------------------------------------------------------------------ stable hallucination on real video (paper Table 4)
def beta():
    s = 'texflux/results/indep/beta_real.json'
    d = load(s)
    write('beta.json', {'experiment': 'beta and persistence on validation-B scenes (post hoc)',
                        'band_edges': d['band_edges_cyc_per_px'], 'groups': d['persistence_groups'], 'summary': d['summary']}, [s])


# ------------------------------------------------------------------ per-scene explorer rows
VAL6 = {  # file -> (generator, level)
    'val6_rdg_mild.json': ('our pipeline (RDG)', 'mild'), 'val6_rdg_hard.json': ('our pipeline (RDG)', 'hard'),
    'val6_rdg_unseen.json': ('our pipeline (RDG)', 'unseen'), 'val6_rrdb_mild.json': ('fine-tuned Real-ESRGAN', 'mild'),
    'val6_rrdb_hard.json': ('fine-tuned Real-ESRGAN', 'hard'), 'val6_resrgan_mild.json': ('official Real-ESRGAN', 'mild'),
    'val6_resrgan_hard.json': ('official Real-ESRGAN', 'hard')}
METHOD = {'in': 'no propagation', 'L': 'bilinear', 'B': 'BFECC + limiter', 'BC': 'cubic BFECC + limiter',
          'CE': 'cubic + energy corr.', 'LZ': 'Lanczos-4', 'LZl': 'Lanczos-4 + limiter', 'MC': 'MacCormack + limiter',
          'OGc': 'OGWM (centred)', 'BA': 'adaptive BFECC'}


def split_cfg(name):
    if name == 'in':
        return 'in', 0.0
    i = len(name.rstrip('0123456789'))
    return name[:i], int(name[i:]) / 10


def explorer():
    cols = ['exp', 'generator', 'level', 'clip', 'method', 'a', 'psnr', 'lpips', 'dists', 'tlp100', 'tof', 'warp_dis',
            'warp_raft', 'e_temporal', 'rho4']
    rows, sources = [], []
    for f, (gen, lvl) in VAL6.items():
        rel = f'texflux/results/val6/{f}'; sources.append(rel); d = load(rel)
        for cfg, m in d['methods'].items():
            meth, a = split_cfg(cfg)
            for clip, r in m['per_clip'].items():
                rows.append(['val6', gen, lvl, clip, METHOD[meth], a, r.get('basicsr_rgb_psnr_db'), r.get('lpips'), None,
                             r.get('tlp100'), r.get('tof'), r.get('warp_error'), None, None, r.get('rho4.0')])
    for f, gen in [('rdgcvt_hard_A.json', 'our pipeline (RDG)'), ('rdgcvt_hard_B.json', 'our pipeline (RDG)'),
                   ('resrgan_hard_A.json', 'official Real-ESRGAN'), ('resrgan_hard_B.json', 'official Real-ESRGAN')]:
        rel = f'texflux/results/indep/{f}'; sources.append(rel); d = load(rel)
        for cfg, m in d['methods'].items():
            meth, a = split_cfg(cfg)
            for clip, r in m['per_clip'].items():
                rows.append(['indep', gen, 'hard', clip, METHOD[meth], a, r.get('psnr'), r.get('lpips'), r.get('dists'),
                             r.get('tlp100'), r.get('tof'), r.get('warp_dis'), r.get('warp_raft'), r.get('e_temporal'),
                             r.get('rho4.0')])
    write('explorer.json', {'columns': cols, 'rows': rows,
                            'metric_direction': {'psnr': 'higher', 'lpips': 'lower', 'dists': 'lower', 'tlp100': 'lower',
                                                 'tof': 'lower', 'warp_dis': 'lower', 'warp_raft': 'lower',
                                                 'e_temporal': 'lower', 'rho4': 'higher'},
                            'metric_label': {'psnr': 'PSNR (dB, RGB)', 'lpips': 'LPIPS', 'dists': 'DISTS',
                                             'tlp100': 'tLPIPS ×100', 'tof': 'tOF', 'warp_dis': 'warp error (DIS)',
                                             'warp_raft': 'warp error (RAFT on GT)', 'e_temporal': 'E_temporal',
                                             'rho4': 'ρ₄ (corr. with GT high band)'}}, sources)


def studio():
    """Per-clip metrics of the three clips shown in the comparison studio (validation 6, hard, our pipeline)."""
    s = 'texflux/results/val6/val6_rdg_hard.json'; d = load(s)
    s2a, s2b = 'texflux/results/indep/rdgcvt_hard_A.json', 'texflux/results/indep/rdgcvt_hard_B.json'
    ia, ib = load(s2a), load(s2b)
    out = {}
    for clip in ('120', '192', '096'):
        row = {}
        for cfg, name in (('in', 'generator'), ('L8', 'bilinear'), ('B8', 'bfecc')):
            r = d['methods'][cfg]['per_clip'].get(clip)
            row[name] = None if r is None else {'psnr': r['basicsr_rgb_psnr_db'], 'lpips': r['lpips'], 'warp': r['warp_error'],
                                                 'tlp100': r['tlp100']}
        lz = ia['methods'].get('LZ8', {}).get('per_clip', {}).get(clip) or ib['methods'].get('LZ8', {}).get('per_clip', {}).get(clip)
        row['lanczos'] = None if lz is None else {'psnr': lz['psnr'], 'lpips': lz['lpips'], 'warp': lz['warp_dis'], 'tlp100': lz['tlp100']}
        out[clip] = row
    write('studio.json', {'experiment': 'val6 (hard, our pipeline), a = 0.8', 'note':
                          'PSNR/LPIPS/warp at a fixed weight a = 0.8 (not the equal-warp comparison used for the hypotheses); '
                          'Lanczos-4 only where the clip is in the 20-scene independent evaluation (DIS warp there).',
                          'clips': out}, [s, s2a, s2b])


def main():
    for f in (convergence, e1, e6, e8, e9, stats, indep, beta, explorer, studio):
        f()
    head = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, cwd=REPO).stdout.strip()
    dirty = subprocess.run(['git', 'status', '--porcelain', 'texflux'], capture_output=True, text=True, cwd=REPO).stdout.strip()
    (OUT / 'build_info.json').write_text(json.dumps({'git_head': head, 'texflux_dirty': bool(dirty),
                                                      'dirty_files': dirty.splitlines()}, indent=1), encoding='utf-8')
    print('head', head, 'dirty' if dirty else 'clean')


if __name__ == '__main__':
    main()
