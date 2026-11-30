"""Markdown tables of the generative VSR study from local_results/raw/*.json -> metrics/tables.md and metrics/summary.json (no hand-copied numbers)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / 'local_results' / 'raw'
NAMES = {'edvr': 'EDVR-REDS', 'edvr_vimeo': 'EDVR-Vimeo', 'star': 'STAR (official settings)', 'star_lora': 'STAR + temporal LoRA A', 'star_bp5': 'STAR + back-projection x5',
         'star_blur0.7': 'STAR + Gaussian blur σ=0.7', 'star_blur1': 'STAR + Gaussian blur σ=1', 'star_blur1.5': 'STAR + Gaussian blur σ=1.5', 'star_blur2': 'STAR + Gaussian blur σ=2',
         'fuse_balanced': 'Fusion EDVR+STAR (σ0.7, g0.6)', 'fuse_perceptual': 'Fusion EDVR+STAR (σ0.7, g0.8)',
         'fuse_stable': 'Fusion EDVR+STAR (σ0.7, g0.8, temporal filter 0.3)', 'fuselora_balanced': 'Fusion EDVR+LoRA (σ0.7, g0.6)',
         'fuselora_perceptual': 'Fusion EDVR+LoRA (σ0.7, g0.8)', 'edvr_usm': 'Control: EDVR + USM (σ1, s0.5)', 'edvr_noise': 'Control: EDVR + white noise (σ3)',
         'lora_a': 'STAR + LoRA A (λ=1)', 'lora_b': 'STAR + LoRA B (λ=0)', 'lora_a_c1': 'STAR + LoRA A, CFG=1', 'star_c1': 'STAR, CFG=1',
         'lr_n900_c1': 'STAR, CFG=1', 'lr_n900_c75': 'STAR (official settings)', 'lr_n500_c1': 'STAR, noise 500, CFG=1', 'edvr_n250_c1': 'EDVR as condition, noise 250, CFG=1',
         'edvr_n250_c3': 'EDVR as condition, noise 250, CFG=3', 'edvr_n500_c1': 'EDVR as condition, noise 500, CFG=1', 'edvr_n500_c75': 'EDVR as condition, noise 500, CFG=7.5',
         'edvr_n900_c1': 'EDVR as condition, noise 900, CFG=1', 'edvr_n900_c75': 'EDVR as condition, noise 900, CFG=7.5', 'noise3': 'Control: white noise σ3',
         'flora_07_08': 'Fusion EDVR+LoRA A (σ0.7, g0.8)', 'fstar_07_08': 'Fusion EDVR+STAR (σ0.7, g0.8)'}
DEG = {'bicubic': 'Bicubic', 'edsr': 'EDSR', 'edvr': 'EDVR-REDS', 'edvr_h2': 'denoised h2 + EDVR', 'edvr_h3': 'denoised h3 + EDVR', 'edvr_h5': 'denoised h5 + EDVR',
       'edvr_h8': 'denoised h8 + EDVR', 'edvr_h12': 'denoised h12 + EDVR', 'edvr_h16': 'denoised h16 + EDVR', 'resrgan': 'Real-ESRGAN', 'star': 'STAR', 'star_lora': 'STAR + LoRA A',
       'resrgan_blur1': 'Control: Real-ESRGAN blur σ1', 'star_blur1': 'Control: STAR blur σ1', 'edvr_blur1': 'Control: EDVR blur σ1', 'edvr_blur2': 'Control: EDVR blur σ2',
       'edvr_noise6': 'Control: EDVR + noise σ6', 'edvr_dn_noise3': 'Control: denoised EDVR + noise σ3', 'edvr_dn_noise6': 'Control: denoised EDVR + noise σ6',
       'edvr_dn_noise10': 'Control: denoised EDVR + noise σ10', 'edvr_dn_usm': 'Control: denoised EDVR + USM', 'fuse_06': 'High-band fusion EDVR+STAR (σ0.7, g0.6)',
       'fuse_dn_06': 'High-band fusion denoised EDVR+STAR (g0.6)', 'fuse_dn_08': 'High-band fusion denoised EDVR+STAR (g0.8)', 'fuse_resrgan_08': 'High-band fusion denoised EDVR+Real-ESRGAN (g0.8)',
       'bf_shrink': 'Band scaling, EDVR only', 'bf_dn5': 'Band fusion EDVR + denoised h5 EDVR', 'bf_star': 'Band fusion EDVR + STAR', 'bf_lora': 'Band fusion EDVR + STAR+LoRA',
       'bf_resrgan': 'Band fusion EDVR + Real-ESRGAN', 'gt': 'Ground truth (reference)'}
DEG_ORDER = [k for k in DEG]
KEYS = ('part1_psnr_db', 'part1_ssim', 'lpips', 'tlp100', 'tlp100_signed', 'tof', 'warp_error')


def load(*files):
    out = {}
    for f in files:
        for n, m in json.loads((RAW / f'{f}.json').read_text(encoding='utf-8'))['methods'].items():
            out.setdefault(n, m)
    return out


def table(methods, names, fid, rename=None):
    head = ['Method', 'PSNR ↑', 'SSIM ↑', 'LPIPS ↓'] + (['FID ↓'] if fid else []) + ['tLP100 ↓', 'signed tLP100', 'tOF ↓', 'warping error']
    rows = ['| ' + ' | '.join(head) + ' |', '|---' + '|---:' * (len(head) - 1) + '|']
    for n in names:
        s = methods[n]['mean_over_clips']
        v = [f'{s[k]:.{d}f}' if s[k] is not None else '—' for k, d in zip(KEYS, (2, 3, 3, 3, 3, 3, 2))]
        v[4] = f"{s['tlp100_signed']:+.3f}"
        if fid:
            v.insert(3, f"{methods[n]['fid']:.2f}")
        rows.append('| ' + ' | '.join([(rename or {}).get(n, NAMES.get(n, n))] + v) + ' |')
    return '\n'.join(rows)


def matched_section():
    """Same-degradation controls (fine-tuned EDVR / Real-ESRGAN), LoRA C/D, second STAR seed, unseen operators, weight transfer."""
    label = {'edvr': 'EDVR-REDS', 'resrgan': 'Real-ESRGAN', 'star': 'STAR (seed 666)', 'star_s2': 'STAR (seed 1234)', 'star_lora': 'STAR + LoRA A (clean data)',
             'lora_a': 'STAR + LoRA A (clean data)', 'lora_c': '★ STAR + LoRA C (λ=1)', 'lora_d': '★ STAR + LoRA D (λ=10)', 'ftedvr': '★ EDVR fine-tuned',
             'ftrrdb': '★ Real-ESRGAN fine-tuned', 'lora_c_blur1': 'LoRA C blur σ1', 'lora_d_blur1': 'LoRA D blur σ1', 'ftrrdb_blur1': 'Real-ESRGAN fine-tuned blur σ1',
             'ftedvr_usm': 'EDVR fine-tuned + unsharp (σ2, 1)', 'ftedvr_n3': 'EDVR fine-tuned + noise σ3', 'edvr_n3': 'EDVR + noise σ3',
             'bfft_shrink': 'Band scaling EDVR fine-tuned', 'bfft_lora_c': 'Band fusion EDVR fine-tuned + LoRA C', 'bfft_star': 'Band fusion EDVR fine-tuned + STAR (seed 1234)',
             'bfft_ftrrdb': 'Band fusion EDVR fine-tuned + Real-ESRGAN fine-tuned'}
    for s, t in (('lora_c', 'LoRA C'), ('star_s2', 'STAR (seed 1234)'), ('ftrrdb', 'Real-ESRGAN fine-tuned')):
        for g in (1, 2, 4, 8):
            label[f'f_{s}_{g}'] = f'High-band fusion EDVR fine-tuned + {t}, σ={g}'
    sources = {'mild': ('deg_mild', 'deg2_mild', 'deg_star_s2_mild', 'deg_lora_c_mild', 'deg_lora_d_mild', 'deg_ft_mild', 'deg_pd_mild'),
               'unseen': ('deg_unseen', 'deg_unseen_ft')}
    sources['hard'] = tuple(f.replace('mild', 'hard') for f in sources['mild'])
    title = {'mild': 'mild', 'hard': 'hard', 'unseen': 'unseen degradation (motion blur + correlated noise + H.264)'}
    out, parts = {}, []
    for level in ('mild', 'hard', 'unseen'):
        m = {}
        for f in sources[level]:
            m.update(json.loads((RAW / f'{f}.json').read_text(encoding='utf-8'))['methods'])
        names = [n for n in label if n in m]
        out[level] = {n: {**{k: m[n]['mean_over_clips'][k] for k in KEYS}, 'fid': m[n]['fid']} for n in names}
        parts += [f'\n## Matched-degradation controls ({title[level]}; ★ = trained on the same degradation distribution and the same 15 clips)\n', table(m, names, True, label),
                  '\n### Per-clip PSNR / LPIPS / warping error\n', '| Method | 000 | 011 | 015 |', '|---|---:|---:|---:|']
        parts += ['| ' + ' | '.join([label[n]] + [f"{c['part1_psnr_db']:.2f} / {c['lpips']:.3f} / {c['warp_error']:.2f}" for c in (
            m[n]['per_clip'][k] for k in ('000', '011', '015'))]) + ' |' for n in names if not n.startswith('f_')]
    parts += ['\n## Band-fusion gain with a matched faithful source (luma PSNR, dB, leave-one-clip-out)\n', '| Data | Baseline E | Second source S | Scale E only | Add S | Net gain of S |', '|---|---|---|---:|---:|---:|']
    for f, data in (('band_star_s2_mild', 'mild'), ('band_star_s2_hard', 'hard'), ('band_lora_c_mild', 'mild'), ('band_lora_c_hard', 'hard'), ('band_lora_d_mild', 'mild'),
                    ('band_lora_d_hard', 'hard'), ('band_ft_mild', 'mild'), ('band_ft_hard', 'hard'), ('band_unseen', 'unseen'), ('band_unseen_ft', 'unseen')):
        r = json.loads((RAW / f'{f}.json').read_text(encoding='utf-8'))
        e = r['faithful'].split('=')[0]
        for n, v in r['methods'].items():
            g, n = v['loco_gain_db'], 'star_s2' if f.startswith('band_ft') and n == 'star' else n
            parts.append(f"| {data} | {label[e]} | {label[n]} | {g['scale_only']:+.3f} | {g['scale_plus_s']:+.3f} | {g['scale_plus_s'] - g['scale_only']:+.3f} |")
    t = json.loads((RAW / 'band_transfer.json').read_text(encoding='utf-8'))
    parts += ['\n## Transfer of band-fusion weights across degradation strengths (luma PSNR relative to plain EDVR, dB, leave-one-clip-out; see band_transfer.json)\n']
    src = {'edvr': 'Scale only', 'star': 'STAR', 'star_lora': 'LoRA A', 'resrgan': 'Real-ESRGAN'}
    combos = [c for c in (['edvr'], ['edvr', 'star'], ['edvr', 'star_lora'], ['edvr', 'resrgan'], ['edvr', 'star', 'star_lora'], ['edvr', 'star', 'resrgan'],
                          ['edvr', 'star_lora', 'resrgan'], ['edvr', 'star', 'star_lora', 'resrgan'])]
    gain = {(r['fit'], r['test'], tuple(r['sources'])): r['gain_db'] for r in t['rows']}
    parts += ['| Second source | mild→mild | hard→mild | hard→hard | mild→hard |', '|---|---:|---:|---:|---:|']
    parts += ['| ' + ' + '.join(src[c] for c in combo[1:] or ['edvr']) + ' | ' + ' | '.join(f'{gain[(a, b, tuple(combo))]:+.3f}' for a, b in (
        ('mild', 'mild'), ('hard', 'mild'), ('hard', 'hard'), ('mild', 'hard'))) + ' |' for combo in combos]
    return out, parts


def main():
    reds = load('reds4_part3', 'reds4_lora', 'reds4_blur')
    dev = load('dev_sweep', 'dev_lora', 'dev_lora_b', 'dev_blur', 'dev_fuse2')
    wild = json.loads((RAW / 'wild_eval.json').read_text(encoding='utf-8'))
    for c, ms in json.loads((RAW / 'wild_resrgan.json').read_text(encoding='utf-8')).items():
        wild[c]['resrgan'] = ms['resrgan']
    for c, ms in json.loads((RAW / 'wild_ft.json').read_text(encoding='utf-8')).items():
        wild[c].update({k: ms[k] for k in ('ftedvr', 'ftrrdb', 'lora_c')})
    parts = ['# Generative VSR metric tables (generated by summarize.py)\n', '## REDS4, three clips x 100 frames\n',
             table(reds, ['edvr', 'star', 'star_bp5', 'star_lora', 'fuse_balanced', 'fuse_perceptual', 'fuse_stable', 'fuselora_balanced',
                          'fuselora_perceptual', 'edvr_usm', 'edvr_noise', 'star_blur0.7', 'star_blur1', 'star_blur1.5', 'star_blur2'], True),
             '\n### Per-clip PSNR / LPIPS / warping error\n']
    sel = ['edvr', 'star', 'star_lora', 'fuse_balanced', 'fuse_perceptual', 'fuselora_perceptual', 'edvr_usm', 'edvr_noise']
    parts += ['| Method | 000 | 011 | 015 |', '|---|---:|---:|---:|'] + ['| ' + ' | '.join([NAMES[n]] + [
        f"{c['part1_psnr_db']:.2f} / {c['lpips']:.3f} / {c['warp_error']:.2f}" for c in (reds[n]['per_clip'][k] for k in ('000', '011', '015'))]) + ' |' for n in sel]
    parts += ['\n## Development clips 001 and 010, 16 frames each: conditioning and sampling settings\n',
              table(dev, ['edvr_vimeo', 'lr_n900_c75', 'lr_n900_c1', 'lr_n500_c1', 'edvr_n250_c1', 'edvr_n250_c3', 'edvr_n500_c1', 'edvr_n500_c75',
                          'edvr_n900_c1', 'edvr_n900_c75'], False),
              '\n## Development clips: LoRA ablation and controls\n',
              table(dev, ['star', 'star_c1', 'lora_a', 'lora_b', 'lora_a_c1', 'star_blur0.7', 'star_blur1', 'star_blur1.5', 'star_blur2', 'fstar_07_08',
                          'flora_07_08', 'edvr', 'noise3'], False, {'edvr': 'EDVR-Vimeo'}), '\n## Wild videos (no ground truth, 32 frames each)\n',
              '| Clip | Method | Sharpness | warping error | LR-consistency PSNR |', '|---|---|---:|---:|---:|']
    label = {'ftedvr': '★ EDVR fine-tuned', 'ftrrdb': '★ Real-ESRGAN fine-tuned', 'lora_c': '★ STAR + LoRA C', 'resrgan': 'Real-ESRGAN', 'bicubic': 'Bicubic', 'edvr': 'EDVR-REDS', 'star': 'STAR', 'star_lora': 'STAR + LoRA A', 'fuse_star': 'Fusion EDVR+STAR (g0.8)', 'fuse_lora': 'Fusion EDVR+LoRA (g0.8)'}
    for c, ms in wild.items():
        for n, v in ms.items():
            parts.append(f"| {c} | {label[n]} | {v['sharpness']:.2f} | {v['warp_error']:.2f} | {v['lr_consistency_psnr']:.2f} |")
    deg = {}
    for level, label_l, dn in (('mild', 'mild', 'h3'), ('hard', 'hard', 'h8')):
        m = {}
        for f in (f'deg_{level}', f'deg2_{level}', f'deg3_{level}'):
            m.update(json.loads((RAW / f'{f}.json').read_text(encoding='utf-8'))['methods'])
        m[f'edvr_{dn}'] = m.pop('edvr_dn')
        deg[level] = m
        names = [n for n in DEG_ORDER if n in m]
        parts += [f'\n## Synthetic degradation ({label_l}): REDS4, three clips x 32 frames, denoising control {dn} (other h values: sweep)\n', table(m, names, True, DEG),
                  '\n### Per-clip PSNR / LPIPS / warping error\n','| Method | 000 | 011 | 015 |', '|---|---:|---:|---:|']
        parts += ['| ' + ' | '.join([DEG[n]] + [f"{c['part1_psnr_db']:.2f} / {c['lpips']:.3f} / {c['warp_error']:.2f}" for c in (m[n]['per_clip'][k] for k in ('000', '011', '015'))]) + ' |'
                  for n in names if n != 'gt']
    parts += ['\n## Gain of the per-band optimal linear fusion (luma PSNR, dB, leave-one-clip-out)\n', '| Data | Baseline E | Second source S | Scale E only | Add S | Net gain of S | In-sample upper bound |', '|---|---|---|---:|---:|---:|---:|']
    for f, data in (('band_reds4', 'clean bicubic'), ('band_mild', 'mild'), ('band_hard', 'hard'), ('band_dn_mild', 'mild'), ('band_dn_hard', 'hard'),
                    ('band_re_mild', 'mild'), ('band_re_hard', 'hard'), ('band_h5_mild', 'mild'), ('band_h5_hard', 'hard')):
        r = json.loads((RAW / f'{f}.json').read_text(encoding='utf-8'))
        for n, v in r['methods'].items():
            g = v['loco_gain_db']
            lab = 'EDVR-Vimeo (positive control)' if n == 'edvr_itself' else DEG.get(n, n)
            parts.append(f"| {data} | {DEG.get(r['faithful'].split('=')[0], r['faithful'].split('=')[0])} | {lab} | {g['scale_only']:+.3f} | {g['scale_plus_s']:+.3f} | "
                         f"{g['scale_plus_s'] - g['scale_only']:+.3f} | {v['oracle_gain_db']['scale_plus_s']:+.3f} |")
    matched, extra = matched_section()
    parts += extra
    (ROOT / 'metrics').mkdir(exist_ok=True)
    (ROOT / 'metrics/tables.md').write_text('\n'.join(parts) + '\n', encoding='utf-8')
    summary = {d: {n: {**{k: m['mean_over_clips'][k] for k in KEYS}, 'fid': m.get('fid')} for n, m in v.items()} for d, v in (('reds4', reds), ('dev', dev))}
    (ROOT / 'metrics/summary.json').write_text(json.dumps({**summary, 'degraded': {l: {n: {**{k: v['mean_over_clips'][k] for k in KEYS}, 'fid': v.get('fid')} for n, v in m.items()} for l, m in deg.items()},
        'matched': matched, 'wild': wild}, indent=1) + '\n', encoding='utf-8')
    print('written')


if __name__ == '__main__':
    main()
