"""Apply the pre-registered criteria of VALIDATION_PLAN_4.md to val4_eval_<level>.json (no other analysis choices).

Method names: rdgs / rdgs1 (RDG-S seeds 0 / 1), rdgcvt / rdgcvt1, lorac (STAR + LoRA C), star (STAR official), ftrrdb, ftedvrv.
  H1  per seed in {0, 1} and level in {mild, hard}: rdgs{s} vs lorac: PSNR higher, LPIPS lower, warp lower, each in the mean and in
      >= 20/30 clips. 12 items.
  H2  per level in {mild, hard, unseen}: rdgs vs star: mean PSNR higher, mean LPIPS lower, mean warp lower. 9 items.
  H3  per level in {mild, hard, unseen}: rdgs vs ftrrdb: PSNR higher and warp lower, each in the mean and in >= 20/30 clips. 6 items.
  H4  exploratory: unseen rdgs vs lorac; phone_day / phone_night: warp of rdgs vs ftrrdb and rdgcvt, rdgcvt - ftrrdb.
"""
import argparse
import json
from pathlib import Path

KEYS = {'psnr': ('part1_psnr_db', False), 'lpips': ('lpips', True), 'warp': ('warp_error', True)}  # (json key, lower is better)


def load(raw, lv):
    return json.loads((raw / f'val4_eval_{lv}.json').read_text(encoding='utf-8'))['methods']


def compare(m, a, b, metric):
    k, lower = KEYS[metric]
    clips = list(m[a]['per_clip'])
    ma, mb = m[a]['mean_over_clips'][k], m[b]['mean_over_clips'][k]
    wins = sum((m[a]['per_clip'][c][k] < m[b]['per_clip'][c][k]) == lower for c in clips)
    return {'a': ma, 'b': mb, 'wins': wins, 'n': len(clips), 'mean_better': (ma < mb) == lower}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--raw', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    v, lines = {'H1': {}, 'H2': {}, 'H3': {}, 'H4': {}}, []
    P = lambda b: 'PASS' if b else 'FAIL'  # noqa: E731
    for lv in ('mild', 'hard'):
        m = load(args.raw, lv)
        for s, x in ((0, ''), (1, '1')):
            for met in KEYS:
                c = compare(m, f'rdgs{x}', 'lorac', met)
                c['pass'] = c['mean_better'] and c['wins'] >= 20
                v['H1'][f'{lv}_s{s}_{met}'] = c
                lines.append(f"H1 {lv:6s} s{s} {met:5s} {c['a']:.4f} vs LoRA C {c['b']:.4f} ({c['wins']}/{c['n']}) {P(c['pass'])}")
    for lv in ('mild', 'hard', 'unseen'):
        m = load(args.raw, lv)
        for met in KEYS:
            c = compare(m, 'rdgs', 'star', met)
            c['pass'] = c['mean_better']
            v['H2'][f'{lv}_{met}'] = c
            lines.append(f"H2 {lv:6s} {met:5s} {c['a']:.4f} vs STAR {c['b']:.4f} ({c['wins']}/{c['n']}) {P(c['pass'])}")
        for met in ('psnr', 'warp'):
            c = compare(m, 'rdgs', 'ftrrdb', met)
            c['pass'] = c['mean_better'] and c['wins'] >= 20
            v['H3'][f'{lv}_{met}'] = c
            lines.append(f"H3 {lv:6s} {met:5s} {c['a']:.4f} vs ftRRDB {c['b']:.4f} ({c['wins']}/{c['n']}) {P(c['pass'])}")
        c = compare(m, 'rdgs', 'ftrrdb', 'lpips')
        v['H3'][f'{lv}_lpips_reported'] = c
        lines.append(f"H3 {lv:6s} lpips {c['a']:.4f} vs ftRRDB {c['b']:.4f} (reported only)")
    m = load(args.raw, 'unseen')
    v['H4']['unseen_vs_lorac'] = {met: compare(m, 'rdgs', 'lorac', met) for met in KEYS}
    lines.append('H4 unseen vs LoRA C: ' + ', '.join(f"{met} {c['a']:.4f}/{c['b']:.4f} ({c['wins']}/30)" for met, c in v['H4']['unseen_vs_lorac'].items()))
    for lv in ('phone_day', 'phone_night'):
        m = load(args.raw, lv)
        w = {n: m[n]['mean_over_clips']['warp_error'] for n in ('rdgs', 'rdgcvt', 'ftrrdb', 'ftedvrv')}
        v['H4'][lv] = {'warp': w, 'rdgs_vs_ftrrdb': compare(m, 'rdgs', 'ftrrdb', 'warp'), 'rdgs_vs_rdgcvt': compare(m, 'rdgs', 'rdgcvt', 'warp'),
                       'rdgcvt_minus_ftrrdb': w['rdgcvt'] - w['ftrrdb'],
                       'lpips': {n: m[n]['mean_over_clips']['lpips'] for n in w}, 'psnr': {n: m[n]['mean_over_clips']['part1_psnr_db'] for n in w}}
        lines.append(f"H4 {lv}: warp " + ', '.join(f'{n} {x:.3f}' for n, x in w.items()) + f"; rdgcvt - ftrrdb {w['rdgcvt'] - w['ftrrdb']:+.3f}")
    v['H1_pass'] = all(c['pass'] for c in v['H1'].values())
    v['H2_pass'] = all(c['pass'] for c in v['H2'].values())
    v['H3_pass'] = all(c['pass'] for k, c in v['H3'].items() if 'pass' in c)
    lines += [f"H1 overall: {P(v['H1_pass'])} ({sum(c['pass'] for c in v['H1'].values())}/12)",
              f"H2 overall: {P(v['H2_pass'])} ({sum(c['pass'] for c in v['H2'].values())}/9)",
              f"H3 overall: {P(v['H3_pass'])} ({sum(c['pass'] for c in v['H3'].values() if 'pass' in c)}/6)"]
    print('\n'.join(lines))
    args.out.write_text(json.dumps(v, indent=1) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
