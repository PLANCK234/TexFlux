"""Apply the pre-registered criteria of VALIDATION_PLAN_3.md to val3_eval_<level>.json (no other analysis choices).

Method names in the JSON: ftrrdb / ftrrdb1 (Real-ESRGAN fine-tuned, seeds 0 / 1), rdgcv / rdgcv1 (cascade generator on the leak-free
EDVR-V restorer), rdgcvt / rdgcvt1 (+ flow-propagated high band), star, rdgc (leaky reference), ftedvr, ftedvrv.
  H1  per seed and level: rdgcvt{s} vs ftrrdb{s}: PSNR higher with >= 20/30 wins; warp lower with >= 20/30; LPIPS <= +0.005. 18 items.
  H2  per seed and level: rdgcv{s} vs ftrrdb{s}: LPIPS lower with >= 20/30 wins and one-sided sign test p < 0.05. 6 items.
  H3  per level: rdgcvt vs star: PSNR higher and LPIPS lower.
  H4  exploratory: rdgc - rdgcv and ftedvr - ftedvrv (PSNR, LPIPS, warp).
"""
import argparse
import json
from math import comb
from pathlib import Path

LEVELS = ('mild', 'hard', 'unseen')
SEEDS = {0: '', 1: '1'}
MARGIN = 0.005


def sign_p(wins, n):
    return sum(comb(n, k) for k in range(wins, n + 1)) / 2 ** n


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--raw', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    v, lines = {'H1': {}, 'H2': {}, 'H3': {}, 'H4': {}}, []
    P = lambda b: 'PASS' if b else 'FAIL'  # noqa: E731
    for lv in LEVELS:
        m = json.loads((args.raw / f'val3_eval_{lv}.json').read_text(encoding='utf-8'))['methods']
        mean = lambda n, k: m[n]['mean_over_clips'][k]  # noqa: E731
        clips = list(m['rdgcvt']['per_clip'])
        wins = lambda a, b, k, lower: sum((m[a]['per_clip'][c][k] < m[b]['per_clip'][c][k]) == lower for c in clips)  # noqa: E731
        for s, x in SEEDS.items():
            t, b, g = f'rdgcvt{x}', f'ftrrdb{x}', f'rdgcv{x}'
            h1 = {k: [mean(t, k), mean(b, k), wins(t, b, k, k != 'part1_psnr_db')] for k in ('part1_psnr_db', 'warp_error', 'lpips')}
            h1['pass'] = {'psnr': h1['part1_psnr_db'][0] > h1['part1_psnr_db'][1] and h1['part1_psnr_db'][2] >= 20,
                          'warp': h1['warp_error'][0] < h1['warp_error'][1] and h1['warp_error'][2] >= 20,
                          'lpips_noninferior': h1['lpips'][0] <= h1['lpips'][1] + MARGIN}
            v['H1'][f'{lv}_s{s}'] = h1
            w2 = wins(g, b, 'lpips', True)
            v['H2'][f'{lv}_s{s}'] = {'lpips': [mean(g, 'lpips'), mean(b, 'lpips')], 'wins': w2, 'sign_p': sign_p(w2, len(clips)),
                                     'pass': mean(g, 'lpips') < mean(b, 'lpips') and w2 >= 20 and sign_p(w2, len(clips)) < 0.05}
            q = h1
            lines.append(f"{lv:7s} s{s} H1 PSNR {q['part1_psnr_db'][0]:.3f} vs {q['part1_psnr_db'][1]:.3f} ({q['part1_psnr_db'][2]}/30) {P(q['pass']['psnr'])} | "
                         f"warp {q['warp_error'][0]:.3f} vs {q['warp_error'][1]:.3f} ({q['warp_error'][2]}/30) {P(q['pass']['warp'])} | "
                         f"LPIPS {q['lpips'][0]:.4f} vs {q['lpips'][1]:.4f} ({q['lpips'][2]}/30) {P(q['pass']['lpips_noninferior'])} || "
                         f"H2 {v['H2'][f'{lv}_s{s}']['lpips'][0]:.4f} vs {v['H2'][f'{lv}_s{s}']['lpips'][1]:.4f} wins {w2}/30 "
                         f"p={v['H2'][f'{lv}_s{s}']['sign_p']:.4f} {P(v['H2'][f'{lv}_s{s}']['pass'])}")
        v['H3'][lv] = {'psnr': [mean('rdgcvt', 'part1_psnr_db'), mean('star', 'part1_psnr_db')], 'lpips': [mean('rdgcvt', 'lpips'), mean('star', 'lpips')]}
        v['H3'][lv]['pass'] = v['H3'][lv]['psnr'][0] > v['H3'][lv]['psnr'][1] and v['H3'][lv]['lpips'][0] < v['H3'][lv]['lpips'][1]
        v['H4'][lv] = {f'{a}-{b}': {k: mean(a, k) - mean(b, k) for k in ('part1_psnr_db', 'lpips', 'warp_error')}
                       for a, b in (('rdgc', 'rdgcv'), ('ftedvr', 'ftedvrv'))}
        lines.append(f"        H3 vs STAR {P(v['H3'][lv]['pass'])} | H4 {json.dumps({k: {kk: round(vv, 4) for kk, vv in d.items()} for k, d in v['H4'][lv].items()})}")
    v['H1_pass'] = all(all(x['pass'].values()) for x in v['H1'].values())
    v['H2_pass'] = all(x['pass'] for x in v['H2'].values())
    v['H3_pass'] = all(x['pass'] for x in v['H3'].values())
    lines += [f"H1 overall: {P(v['H1_pass'])}", f"H2 overall: {P(v['H2_pass'])}", f"H3 overall: {P(v['H3_pass'])}"]
    print('\n'.join(lines))
    args.out.write_text(json.dumps(v, indent=1) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
