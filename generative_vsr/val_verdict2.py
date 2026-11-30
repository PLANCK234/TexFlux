"""Apply the pre-registered criteria of VALIDATION_PLAN_2.md to val2_eval_<level>.json (no other analysis choices).

  H1  per level, rdgct vs ftrrdb: PSNR higher with >= 20/30 clip wins; warp lower with >= 20/30; mean LPIPS <= ftrrdb + 0.005.
      Passes only if all 9 comparisons hold.
  H2  per level, rdgc vs ftrrdb: mean LPIPS lower with >= 20/30 clip wins and one-sided sign test p < 0.05.
  H3  per level, rdgc vs rdg: mean LPIPS lower.
  H4  per level, rdgct vs star: mean PSNR higher and mean LPIPS lower.
"""
import argparse
import json
from math import comb
from pathlib import Path

LEVELS = ('mild', 'hard', 'unseen')
MARGIN = 0.005


def sign_p(wins, n):
    return sum(comb(n, k) for k in range(wins, n + 1)) / 2 ** n


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--raw', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    v, lines = {'H1': {}, 'H2': {}, 'H3': {}, 'H4': {}}, []
    for lv in LEVELS:
        m = json.loads((args.raw / f'val2_eval_{lv}.json').read_text(encoding='utf-8'))['methods']
        mean = lambda n, k: m[n]['mean_over_clips'][k]  # noqa: E731
        clips = list(m['rdgct']['per_clip'])
        wins = lambda a, b, k, lower: sum((m[a]['per_clip'][c][k] < m[b]['per_clip'][c][k]) == lower for c in clips)  # noqa: E731
        h1 = {'psnr': [mean('rdgct', 'part1_psnr_db'), mean('ftrrdb', 'part1_psnr_db'), wins('rdgct', 'ftrrdb', 'part1_psnr_db', False)],
              'warp': [mean('rdgct', 'warp_error'), mean('ftrrdb', 'warp_error'), wins('rdgct', 'ftrrdb', 'warp_error', True)],
              'lpips': [mean('rdgct', 'lpips'), mean('ftrrdb', 'lpips'), wins('rdgct', 'ftrrdb', 'lpips', True)]}
        h1['pass'] = {'psnr': h1['psnr'][0] > h1['psnr'][1] and h1['psnr'][2] >= 20,
                      'warp': h1['warp'][0] < h1['warp'][1] and h1['warp'][2] >= 20,
                      'lpips_noninferior': h1['lpips'][0] <= h1['lpips'][1] + MARGIN}
        v['H1'][lv] = h1
        w2 = wins('rdgc', 'ftrrdb', 'lpips', True)
        v['H2'][lv] = {'lpips': [mean('rdgc', 'lpips'), mean('ftrrdb', 'lpips')], 'wins': w2, 'sign_p': sign_p(w2, len(clips)),
                       'pass': mean('rdgc', 'lpips') < mean('ftrrdb', 'lpips') and w2 >= 20 and sign_p(w2, len(clips)) < 0.05}
        v['H3'][lv] = {'lpips': [mean('rdgc', 'lpips'), mean('rdg', 'lpips')], 'pass': mean('rdgc', 'lpips') < mean('rdg', 'lpips')}
        v['H4'][lv] = {'psnr': [mean('rdgct', 'part1_psnr_db'), mean('star', 'part1_psnr_db')], 'lpips': [mean('rdgct', 'lpips'), mean('star', 'lpips')],
                       'pass': mean('rdgct', 'part1_psnr_db') > mean('star', 'part1_psnr_db') and mean('rdgct', 'lpips') < mean('star', 'lpips')}
        P = lambda b: 'PASS' if b else 'FAIL'  # noqa: E731
        lines.append(f"{lv:7s} H1 PSNR {h1['psnr'][0]:.3f} vs {h1['psnr'][1]:.3f} ({h1['psnr'][2]}/30) {P(h1['pass']['psnr'])} | "
                     f"warp {h1['warp'][0]:.3f} vs {h1['warp'][1]:.3f} ({h1['warp'][2]}/30) {P(h1['pass']['warp'])} | "
                     f"LPIPS {h1['lpips'][0]:.4f} vs {h1['lpips'][1]:.4f} ({h1['lpips'][2]}/30) {P(h1['pass']['lpips_noninferior'])}")
        lines.append(f"        H2 {v['H2'][lv]['lpips'][0]:.4f} vs {v['H2'][lv]['lpips'][1]:.4f} wins {w2}/30 p={v['H2'][lv]['sign_p']:.4f} "
                     f"{P(v['H2'][lv]['pass'])} | H3 {P(v['H3'][lv]['pass'])} | H4 {P(v['H4'][lv]['pass'])}")
    for h in ('H1', 'H2', 'H3', 'H4'):
        v[f'{h}_pass'] = all((all(x['pass'].values()) if h == 'H1' else x['pass']) for x in v[h].values())
        lines.append(f"{h} overall: {'PASS' if v[f'{h}_pass'] else 'FAIL'}")
    print('\n'.join(lines))
    args.out.write_text(json.dumps(v, indent=1) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
