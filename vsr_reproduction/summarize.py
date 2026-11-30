"""Turn benchmark / analysis JSON into compact summaries and Markdown tables.

Reference numbers are quoted from the EDVR paper (arXiv:1905.02716):
Table 3 (REDS4, x4 SR clean, RGB, no border crop) and Table 2 (Vimeo-90K-T).
"""
import argparse
import json
import sys
from pathlib import Path

PAPER_REDS4 = {'000': (28.01, 0.8250), '011': (32.17, 0.8864), '015': (34.06, 0.9206), '020': (30.09, 0.8881)}
PAPER_REDS4_BICUBIC = {'000': (24.55, 0.6489), '011': (26.06, 0.7261), '015': (28.52, 0.8034), '020': (25.41, 0.7386)}
PAPER_VIMEO = {'y': (37.61, 0.9489), 'rgb': (35.79, 0.9374)}
NAMES = {'bicubic': 'Bicubic', 'lanczos': 'Lanczos', 'temporal': 'Temporal [1,2,1]', 'edsr': 'EDSR (baselines)',
         'edvr_vimeo': 'EDVR-L, Vimeo model', 'edvr_reds': 'EDVR-L, REDS model',
         'edvr_reds_static': 'EDVR-L REDS, static input', 'edvr_reds_noalign': 'EDVR-L REDS, zero offsets',
         'tecogan': 'TecoGAN (as released)', 'tecogan_phase': 'TecoGAN (phase-corrected input)'}
for _b, _n in (('bicubic', 'Bicubic'), ('temporal', 'Temporal [1,2,1]')):
    for _c, _s in (('05', 0.5), ('10', 1.0), ('20', 2.0)):
        NAMES[f'{_b}_usm{_c}'] = f'{_n} + unsharp {_s}'
MAIN = ['bicubic', 'lanczos', 'temporal', 'edsr', 'edvr_vimeo', 'edvr_reds', 'tecogan', 'tecogan_phase']


def load(path):
    """Load one JSON, or merge several runs of the same clips method by method."""
    if not path:
        return None
    if isinstance(path, (list, tuple)):
        runs = [load(x) for x in path]
        base = runs[0]
        for other in runs[1:]:
            if other['clips'] != base['clips']:
                raise ValueError('Cannot merge runs over different clips')
            for m, v in other['methods'].items():
                if m in base['methods']:
                    raise ValueError(f'Method {m} appears in two runs')
                base['methods'][m] = v
        return base
    return json.loads(Path(path).read_text(encoding='utf-8'))


def fmt(value, digits):
    return '—' if value is None else f'{value:.{digits}f}'


def video_table(data, methods, note=''):
    lines = [f'**{data["dataset"]}** ({len(data["clips"])} clips{note})', '',
             '| Method | PSNR ↑ | SSIM ↑ | PSNR (paper protocol) ↑ | SSIM (paper protocol) ↑ | LPIPS ↓ | tLP100 ↓ | FID ↓ | s/frame |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for m in methods:
        if m not in data['methods']:
            continue
        s, fid = data['methods'][m]['mean_over_clips'], data['methods'][m]['fid']
        lines.append(f'| {NAMES[m]} | {fmt(s["part1_psnr_db"], 3)} | {fmt(s["part1_ssim"], 4)} | '
                     f'{fmt(s["basicsr_rgb_psnr_db"], 3)} | {fmt(s["basicsr_rgb_ssim"], 4)} | {fmt(s["lpips"], 4)} | '
                     f'{fmt(s["tlp100"], 3)} | {fmt(fid, 2)} | {fmt(s["seconds_per_frame"], 3)} |')
    return '\n'.join(lines)


def reproduction_table(reds4, vimeo):
    lines = ['| Data | Clip | Ours PSNR / SSIM | Paper PSNR / SSIM | Δ PSNR |', '|---|---|---:|---:|---:|']
    ours_p, ours_s, paper_p, paper_s = [], [], [], []
    for clip in reds4['clips']:
        c = reds4['methods']['edvr_reds']['per_clip'][clip]
        pp, ps = PAPER_REDS4[clip]
        ours_p.append(c['basicsr_rgb_psnr_db']); ours_s.append(c['basicsr_rgb_ssim'])
        paper_p.append(pp); paper_s.append(ps)
        lines.append(f'| REDS4, RGB | {clip} | {c["basicsr_rgb_psnr_db"]:.2f} / {c["basicsr_rgb_ssim"]:.4f} | '
                     f'{pp:.2f} / {ps:.4f} | {c["basicsr_rgb_psnr_db"] - pp:+.2f} |')
    n = len(ours_p)
    lines.append(f'| REDS4, RGB | mean of these {n} | {sum(ours_p) / n:.2f} / {sum(ours_s) / n:.4f} | '
                 f'{sum(paper_p) / n:.2f} / {sum(paper_s) / n:.4f} | {(sum(ours_p) - sum(paper_p)) / n:+.2f} |')
    if vimeo:
        s = vimeo['methods']['edvr_vimeo']['summary']
        for key, label in (('y', 'Y'), ('rgb', 'RGB')):
            pp, ps = PAPER_VIMEO[key]
            lines.append(f'| Vimeo90K-T, {label} | all {len(vimeo["clips"])} | {s[f"basicsr_{key}_psnr_db"]:.2f} / '
                         f'{s[f"basicsr_{key}_ssim"]:.4f} | {pp:.2f} / {ps:.4f} | {s[f"basicsr_{key}_psnr_db"] - pp:+.2f} |')
    lines += ['', 'Bicubic sanity check (ours: OpenCV; paper: presumably MATLAB bicubic):', '',
              '| Clip | Ours (OpenCV bicubic) | Paper bicubic |', '|---|---:|---:|']
    for clip in reds4['clips']:
        c = reds4['methods']['bicubic']['per_clip'][clip]
        pp, ps = PAPER_REDS4_BICUBIC[clip]
        lines.append(f'| {clip} | {c["basicsr_rgb_psnr_db"]:.2f} / {c["basicsr_rgb_ssim"]:.4f} | {pp:.2f} / {ps:.4f} |')
    return '\n'.join(lines)


def vimeo_table(vimeo):
    lines = [f'**Vimeo90K-T** ({len(vimeo["clips"])} clips, centre frame)', '',
             '| Method | Y PSNR ↑ | Y SSIM ↑ | RGB PSNR ↑ | RGB SSIM ↑ | PSNR (baselines) ↑ | SSIM (baselines) ↑ | LPIPS ↓ | FID ↓ | s/clip |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for m in MAIN:
        if m not in vimeo['methods']:
            continue
        s = vimeo['methods'][m]['summary']
        lines.append(f'| {NAMES[m]} | {s["basicsr_y_psnr_db"]:.3f} | {s["basicsr_y_ssim"]:.4f} | '
                     f'{s["basicsr_rgb_psnr_db"]:.3f} | {s["basicsr_rgb_ssim"]:.4f} | {s["part1_psnr_db"]:.3f} | '
                     f'{s["part1_ssim"]:.4f} | {s["lpips"]:.4f} | {fmt(s["fid"], 2)} | {s["seconds_per_clip"]:.3f} |')
    return '\n'.join(lines)


def vimeo_gain_stats(vimeo, a='edvr_vimeo', b='edsr'):
    pa = vimeo['methods'][a]['per_clip']['basicsr_y_psnr_db']
    pb = vimeo['methods'][b]['per_clip']['basicsr_y_psnr_db']
    gains = sorted(x - y for x, y in zip(pa, pb))
    n = len(gains)
    return {'pair': f'{a} - {b}', 'clips': n, 'mean_db': sum(gains) / n, 'median_db': gains[n // 2],
            'p10_db': gains[n // 10], 'p90_db': gains[9 * n // 10], 'fraction_positive': sum(g > 0 for g in gains) / n}


def ablation_table(reds4):
    lines = ['| Variant | PSNR (paper protocol) ↑ | SSIM ↑ | LPIPS ↓ | tLP100 ↓ | Δ PSNR vs full |', '|---|---:|---:|---:|---:|---:|']
    base = reds4['methods']['edvr_reds']['mean_over_clips']['basicsr_rgb_psnr_db']
    for m in ['edvr_reds', 'edvr_reds_noalign', 'edvr_reds_static', 'edsr']:
        if m in reds4['methods']:
            s = reds4['methods'][m]['mean_over_clips']
            lines.append(f'| {NAMES[m]} | {s["basicsr_rgb_psnr_db"]:.3f} | {s["basicsr_rgb_ssim"]:.4f} | {s["lpips"]:.4f} | '
                         f'{s["tlp100"]:.3f} | {s["basicsr_rgb_psnr_db"] - base:+.3f} |')
    return '\n'.join(lines)


def temporal_table(paths):
    """Mean over clips of temporal_metrics.py summaries."""
    runs = [load(p) for p in paths]
    methods = list(runs[0]['methods'])
    keys = ['tlp100', 'tlp100_signed', 'tof', 'warp_error']
    out = {m: {k: sum(r['methods'][m]['summary'][k] for r in runs) / len(runs) for k in keys} for m in methods}
    gt_warp = sum(r['methods'][methods[0]]['summary']['warp_error_gt'] for r in runs) / len(runs)
    lines = [f'REDS4 {len(runs)} clips; GT\'s own warping error {gt_warp:.3f}', '',
             '| Method | tLP100 ↓ | signed tLP100 (0 best) | tOF ↓ | warping error ↓ |', '|---|---:|---:|---:|---:|']
    for m in methods:
        s = out[m]
        lines.append(f'| {NAMES.get(m, m)} | {s["tlp100"]:.3f} | {s["tlp100_signed"]:+.3f} | {s["tof"]:.3f} | {s["warp_error"]:.3f} |')
    return '\n'.join(lines), {'clips': [r['gt'] for r in runs], 'warp_error_gt': gt_warp, 'methods': out}


def wild_tables(synthetic, real):
    parts = []
    if synthetic:
        lines = ['| Clip | Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | tLP100 ↓ | signed tLP100 |', '|---|---|---:|---:|---:|---:|---:|']
        for clip in synthetic['clips']:
            for m in MAIN:
                if m in synthetic['methods']:
                    c = synthetic['methods'][m]['per_clip'][clip]
                    lines.append(f'| {clip} | {NAMES[m]} | {c["part1_psnr_db"]:.3f} | {c["part1_ssim"]:.4f} | {c["lpips"]:.4f} | '
                                 f'{c["tlp100"]:.3f} | {c["tlp100_signed"]:+.3f} |')
        parts += ['## Wild videos, protocol A (synthetic x4, baselines protocol)', '\n'.join(lines)]
    if real:
        lines = ['| Clip | Method | sharpness | vs Bicubic | warp error (input motion) ↓ | s/frame |', '|---|---|---:|---:|---:|---:|']
        for clip in real['clips']:
            base = real['methods']['bicubic']['per_clip'][clip]['sharpness']
            for m in MAIN:
                if m in real['methods']:
                    c = real['methods'][m]['per_clip'][clip]
                    lines.append(f'| {clip} | {NAMES[m]} | {c["sharpness"]:.3f} | {100 * (c["sharpness"] / base - 1):+.1f}% | '
                                 f'{c["warp_error"]:.3f} | {c["seconds_per_frame"]:.3f} |')
        parts += ['## Wild videos, protocol B (native crop, no ground truth)', '\n'.join(lines)]
    return parts


def unsharp_table(data):
    order = ['bicubic', 'bicubic_usm05', 'bicubic_usm10', 'bicubic_usm20',
             'temporal', 'temporal_usm05', 'temporal_usm10', 'temporal_usm20']
    lines = [f'REDS4 ({len(data["clips"])} clips), baselines protocol; unsharp = (1+s)*img - s*GaussianBlur(sigma 1)', '',
             '| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | tLP100 ↓ | signed tLP100 | tOF ↓ | warp error |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for m in order:
        if m in data['methods']:
            s = data['methods'][m]['mean_over_clips']
            lines.append(f'| {NAMES[m]} | {s["part1_psnr_db"]:.3f} | {s["part1_ssim"]:.4f} | {s["lpips"]:.4f} | '
                         f'{s["tlp100"]:.3f} | {fmt(s.get("tlp100_signed"), 3)} | {fmt(s.get("tof"), 3)} | '
                         f'{fmt(s.get("warp_error"), 3)} |')
    return '\n'.join(lines)


def bd_table(bi, bd):
    lines = ['REDS4, baselines protocol. BI = MATLAB bicubic LR (REDS bicubic LR); BD = Gaussian blur sigma 1.5 + [::4, ::4] '
             '(TecoGAN training degradation)', '',
             '| Method | PSNR on BI ↑ | PSNR on BD ↑ | Δ | LPIPS on BI ↓ | LPIPS on BD ↓ |', '|---|---:|---:|---:|---:|---:|']
    for m in MAIN:
        if m in bd['methods'] and m in bi['methods']:
            a, b = bi['methods'][m]['mean_over_clips'], bd['methods'][m]['mean_over_clips']
            lines.append(f'| {NAMES[m]} | {a["part1_psnr_db"]:.3f} | {b["part1_psnr_db"]:.3f} | '
                         f'{b["part1_psnr_db"] - a["part1_psnr_db"]:+.3f} | {a["lpips"]:.4f} | {b["lpips"]:.4f} |')
    return '\n'.join(lines)


def phase_table(bi, gc, bt, bd):
    """Blur kernel x sampling phase; every model scored with the LR grid it expects and with the other one."""
    cells = [('bicubic kernel, centred grid (REDS bicubic LR)', bi), ('bicubic kernel, top-left grid', bt),
             ('Gaussian kernel, centred grid', gc), ('Gaussian kernel, top-left grid (TecoGAN training)', bd)]
    lines = ['REDS4, baselines protocol, PSNR / LPIPS', '',
             '| Method | ' + ' | '.join(name for name, _ in cells) + ' |', '|---|' + '---:|' * len(cells)]
    for m in MAIN:
        row = []
        for _, data in cells:
            s = data['methods'][m]['mean_over_clips'] if m in data['methods'] else None
            row.append(f'{s["part1_psnr_db"]:.2f} / {s["lpips"]:.3f}' if s else '—')
        if m in ('bicubic', 'edsr', 'edvr_vimeo', 'edvr_reds', 'tecogan'):
            lines.append(f'| {NAMES[m]} | ' + ' | '.join(row) + ' |')
    return '\n'.join(lines)


def tecogan_temporal_table(bi, tg, bt, bd_t):
    lines = ['| Input | PSNR ↑ | SSIM ↑ | LPIPS ↓ | FID ↓ | tLP100 ↓ | signed tLP100 | tOF ↓ | warp error |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for label, data in (('REDS bicubic LR (centred grid)', tg), ('bicubic kernel, top-left grid', bt),
                        ('Gaussian kernel, top-left grid', bd_t)):
        s = data['methods']['tecogan']['mean_over_clips']
        lines.append(f'| {label} | {s["part1_psnr_db"]:.3f} | {s["part1_ssim"]:.4f} | {s["lpips"]:.4f} | '
                     f'{data["methods"]["tecogan"]["fid"]:.2f} | {s["tlp100"]:.3f} | {s["tlp100_signed"]:+.3f} | '
                     f'{s["tof"]:.3f} | {s["warp_error"]:.3f} |')
    return '\n'.join(lines)


def compact(data):
    if data is None:
        return None
    out = {k: v for k, v in data.items() if k not in ('methods', 'clips')}
    out['clips'] = data['clips'] if len(data['clips']) <= 40 else f'{len(data["clips"])} clips'
    out['methods'] = {}
    for m, v in data['methods'].items():
        entry = {'description': v['description']}
        for key in ('mean_over_clips', 'fid', 'per_clip', 'summary'):
            if key in v and not (key == 'per_clip' and isinstance(v[key], dict) and 'lpips' in v[key]
                                 and isinstance(v[key]['lpips'], list)):
                entry[key] = v[key]
        out['methods'][m] = entry
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reds4', nargs='+', required=True)
    p.add_argument('--reds-val', nargs='+')
    p.add_argument('--reds-sample', nargs='+', help='benchmark.py JSON for the 17 REDS-sample clips outside REDS4')
    p.add_argument('--vimeo', nargs='+')
    p.add_argument('--analysis')
    p.add_argument('--speed')
    p.add_argument('--temporal', nargs='*', default=[], help='temporal_metrics.py JSON files (one per clip)')
    p.add_argument('--wild-synthetic', nargs='+', help='benchmark.py JSON for the wild videos (protocol A)')
    p.add_argument('--wild-real', nargs='+', help='wild_nogt.py JSON for the wild videos (protocol B)')
    p.add_argument('--unsharp', help='benchmark.py JSON of the unsharp-masking run (REDS4)')
    p.add_argument('--bd', nargs='+', help='benchmark.py JSON(s) of the REDS4 BD-degradation run')
    p.add_argument('--out-dir', type=Path, required=True, help='Writes *_summary.json and tables.md')
    p.add_argument('--gauss-center', help='benchmark.py JSON: Gaussian kernel, centred grid (REDS4)')
    p.add_argument('--bicubic-topleft', help='benchmark.py JSON: bicubic kernel, top-left grid (REDS4)')
    p.add_argument('--bd-temporal', help='TecoGAN BD run with tOF / warping error')
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    reds4, val, vimeo, analysis = load(args.reds4), load(args.reds_val), load(args.vimeo), load(args.analysis)
    sample = load(args.reds_sample)
    parts = ['## Reproduction check', reproduction_table(reds4, vimeo),
             '## REDS4', video_table(reds4, MAIN, '; held out from EDVR-REDS training'),
             '## Ablations (REDS4)', ablation_table(reds4)]
    if args.temporal:
        text, data = temporal_table(args.temporal)
        parts += ['## Temporal consistency (REDS4)', text]
        (args.out_dir / 'reds4_temporal_summary.json').write_text(json.dumps(data, indent=1) + '\n', encoding='utf-8')
    if args.speed:
        speed = load(args.speed)
        rows = [f'| {k} | {v["params_m"]:.2f} | {v["latency_ms_320x180"]:.1f} |' for k, v in speed.items()
                if isinstance(v, dict) and 'params_m' in v]
        parts += ['## Speed (320x180 LR -> 1280x720)', '| Model | Params (M) | Median latency (ms) |\n|---|---:|---:|\n'
                  + '\n'.join(rows), f'GPU load before/after: {speed.get("gpu_load_before")} / {speed.get("gpu_load_after")}']
        (args.out_dir / 'speed.json').write_text(json.dumps(speed, indent=1) + '\n', encoding='utf-8')
    if sample:
        parts += ['## REDS-sample, other 17 clips', video_table(sample, MAIN, '; EDVR-REDS was trained on these clips')]
    if val:
        parts += ['## REDS validation', video_table(val, MAIN, '; EDVR-REDS was trained on these clips')]
    gap_rows = []
    for label, data, seen in (('REDS4 (000/011/015)', reds4, 'no'), ('REDS-sample other 17', sample, 'yes'),
                              ('REDS val 30', val, 'yes')):
        if data and all(m in data['methods'] for m in ('edvr_reds', 'edvr_vimeo', 'edsr')):
            s = {m: data['methods'][m]['mean_over_clips']['basicsr_rgb_psnr_db'] for m in ('edvr_reds', 'edvr_vimeo', 'edsr')}
            gap_rows.append(f'| {label} | {seen} | {s["edsr"]:.3f} | {s["edvr_vimeo"]:.3f} | {s["edvr_reds"]:.3f} | '
                            f'{s["edvr_reds"] - s["edvr_vimeo"]:+.3f} | {s["edvr_vimeo"] - s["edsr"]:+.3f} |')
    if len(gap_rows) > 1:
        parts += ['## Seen vs unseen clips (PSNR, paper protocol)',
                  '| Clips | Seen by EDVR-REDS in training | EDSR | EDVR Vimeo | EDVR REDS | REDS − Vimeo | Vimeo − EDSR |\n'
                  '|---|---|---:|---:|---:|---:|---:|\n' + '\n'.join(gap_rows)]
    if vimeo:
        stats = vimeo_gain_stats(vimeo)
        parts += ['## Vimeo90K-T', vimeo_table(vimeo), '',
                  f'Per-clip Y-PSNR gain {stats["pair"]}: mean {stats["mean_db"]:+.3f} dB, median {stats["median_db"]:+.3f}, '
                  f'10th-90th pct [{stats["p10_db"]:+.3f}, {stats["p90_db"]:+.3f}], positive on {100 * stats["fraction_positive"]:.1f}% of clips']
        (args.out_dir / 'vimeo_gain_stats.json').write_text(json.dumps(stats, indent=1) + '\n', encoding='utf-8')
    if args.unsharp:
        parts += ['## Unsharp masking (baselines extra)', unsharp_table(load(args.unsharp))]
    if args.bd:
        parts += ['## Degradation mismatch: BI vs BD inputs (REDS4)', bd_table(reds4, load(args.bd))]
    if args.bd and args.gauss_center and args.bicubic_topleft:
        gc, bt = load(args.gauss_center), load(args.bicubic_topleft)
        parts += ['## Blur kernel x sampling phase (REDS4)', phase_table(reds4, gc, bt, load(args.bd))]
        if args.bd_temporal:
            parts += ['### TecoGAN on the three inputs', tecogan_temporal_table(reds4, reds4, bt, load(args.bd_temporal))]
        for name, data in (('reds4_gauss_center', gc), ('reds4_bicubic_topleft', bt), ('reds4_bd', load(args.bd))):
            (args.out_dir / f'{name}_summary.json').write_text(json.dumps(compact(data), indent=1) + '\n', encoding='utf-8')
    if args.unsharp:
        (args.out_dir / 'reds4_unsharp_summary.json').write_text(
            json.dumps(compact(load(args.unsharp)), indent=1) + '\n', encoding='utf-8')
    wild_a, wild_b = load(args.wild_synthetic), load(args.wild_real)
    parts += wild_tables(wild_a, wild_b)
    if wild_b:
        b = {k: v for k, v in wild_b.items() if k != 'methods'}
        b['methods'] = {m: {'description': v['description'], 'per_clip': v['per_clip']} for m, v in wild_b['methods'].items()}
        (args.out_dir / 'wild_real_summary.json').write_text(json.dumps(b, indent=1) + '\n', encoding='utf-8')
    for name, data in (('reds4', reds4), ('reds_sample17', sample), ('reds_val', val), ('vimeo', vimeo),
                       ('wild_synthetic', wild_a)):
        if data is not None:
            (args.out_dir / f'{name}_summary.json').write_text(json.dumps(compact(data), indent=1) + '\n', encoding='utf-8')
    if analysis:
        pos = analysis['per_relative_position']
        val_ = lambda r, k: pos[r][k]['mean'] if pos[r].get(k) else None  # noqa: E731
        lines = ['| Neighbour | flow (moving px) | offset magnitude | cos(offset, flow) | EPE moving | EPE visible | '
                 'EPE occluded | occluded % | attention | rel. attention visible | rel. attention occluded |',
                 '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for r in pos:
            if r == '+0':
                lines.append(f'| t{r} (reference) | — | — | — | — | — | — | — | {val_(r, "attention_mean"):.3f} | 1 | 1 |')
                continue
            lines.append(f'| t{r} | {val_(r, "flow_mag_moving"):.2f} | {val_(r, "offset_mag_moving"):.2f} | '
                         f'{val_(r, "cos_moving"):.3f} | {val_(r, "epe_moving"):.2f} | {val_(r, "epe_visible"):.2f} | '
                         f'{val_(r, "epe_occluded"):.2f} | {100 * val_(r, "occluded_fraction"):.1f} | '
                         f'{val_(r, "attention_mean"):.3f} | {val_(r, "rel_attn_visible"):.3f} | {val_(r, "rel_attn_occluded"):.3f} |')
        parts += ['## PCD offsets and TSA attention (REDS4, every 10th frame)', '\n'.join(lines)]
        a = {k: v for k, v in analysis.items() if k != 'records'}
        (args.out_dir / 'edvr_analysis_summary.json').write_text(json.dumps(a, indent=1) + '\n', encoding='utf-8')
    text = '\n\n'.join(parts) + '\n'
    (args.out_dir / 'tables.md').write_text(text, encoding='utf-8')
    sys.stdout.reconfigure(encoding='utf-8')  # Windows consoles default to a legacy code page
    print(text)


if __name__ == '__main__':
    main()
