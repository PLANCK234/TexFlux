"""Apply the pre-registered criteria of VALIDATION_PLAN.md to the evaluation JSONs (no other analysis choices).

  H1  per level: gated vs ftedvr -> mean PSNR higher, mean LPIPS lower with >= 20/30 clip wins (one-sided sign test p < 0.05),
      mean warping error lower. Passes only if all 9 comparisons hold.
  H2  per level: gated PSNR above star, lorac, resrgan, ftrrdb.
  H3  calibration ratio R (calibration_probe.py): LoRA C hard > mild; STAR mild < LoRA C mild.
  H4  exploratory: gated vs tex.
"""
import argparse
import json
from math import comb
from pathlib import Path

LEVELS = ('mild', 'hard', 'unseen')


def sign_p(wins, n):
    return sum(comb(n, k) for k in range(wins, n + 1)) / 2 ** n


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--raw', type=Path, required=True, help='folder with val_eval_<level>.json and val_calib_*.json')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    verdict, lines = {'H1': {}, 'H2': {}, 'H4': {}}, []
    for lv in LEVELS:
        m = json.loads((args.raw / f'val_eval_{lv}.json').read_text(encoding='utf-8'))['methods']
        mean = lambda n, k: m[n]['mean_over_clips'][k]  # noqa: E731
        clips = list(m['gated']['per_clip'])
        wins = sum(m['gated']['per_clip'][c]['lpips'] < m['ftedvr']['per_clip'][c]['lpips'] for c in clips)
        h1 = {'psnr': [mean('gated', 'part1_psnr_db'), mean('ftedvr', 'part1_psnr_db')],
              'lpips': [mean('gated', 'lpips'), mean('ftedvr', 'lpips')], 'lpips_wins': [wins, len(clips)], 'sign_p': sign_p(wins, len(clips)),
              'warp': [mean('gated', 'warp_error'), mean('ftedvr', 'warp_error')]}
        h1['pass'] = {'psnr': h1['psnr'][0] > h1['psnr'][1], 'lpips': h1['lpips'][0] < h1['lpips'][1] and wins >= 20 and h1['sign_p'] < 0.05,
                      'warp': h1['warp'][0] < h1['warp'][1]}
        verdict['H1'][lv] = h1
        verdict['H2'][lv] = {n: mean('gated', 'part1_psnr_db') > mean(n, 'part1_psnr_db') for n in ('star', 'lorac', 'resrgan', 'ftrrdb')}
        verdict['H4'][lv] = {k: [mean('gated', k), mean('tex', k)] for k in ('part1_psnr_db', 'lpips', 'warp_error')}
        lines.append(f"{lv:7s} H1 PSNR {h1['psnr'][0]:.3f} vs {h1['psnr'][1]:.3f} {'PASS' if h1['pass']['psnr'] else 'FAIL'} | "
                     f"LPIPS {h1['lpips'][0]:.4f} vs {h1['lpips'][1]:.4f}, wins {wins}/{len(clips)} p={h1['sign_p']:.4f} {'PASS' if h1['pass']['lpips'] else 'FAIL'} | "
                     f"warp {h1['warp'][0]:.3f} vs {h1['warp'][1]:.3f} {'PASS' if h1['pass']['warp'] else 'FAIL'} | H2 {verdict['H2'][lv]}")
    verdict['H1_pass'] = all(all(v['pass'].values()) for v in verdict['H1'].values())
    r = {n: json.loads((args.raw / f'val_calib_{n}.json').read_text(encoding='utf-8'))['R_all'] for n in ('lorac_mild', 'lorac_hard', 'star_mild')}
    verdict['H3'] = {'R': r, 'lorac_hard_gt_mild': r['lorac_hard'] > r['lorac_mild'], 'star_mild_lt_lorac_mild': r['star_mild'] < r['lorac_mild']}
    lines += [f"H1 overall: {'PASS' if verdict['H1_pass'] else 'FAIL'}", f"H3: {verdict['H3']}"]
    print('\n'.join(lines))
    args.out.write_text(json.dumps(verdict, indent=1) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
