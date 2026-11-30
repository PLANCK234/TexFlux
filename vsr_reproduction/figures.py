"""Figures for the EDVR reproduction from benchmark JSON files and saved frames.

  curves   per-frame PSNR over time for each clip (benchmark.py JSON)
  profile  temporal x-t profile: one HR image row stacked over time, per method
  tradeoff PSNR vs LPIPS scatter with tLP100 as marker size
  vimeo-gain  Vimeo90K-T per-clip gain over EDSR binned by motion (vimeo_motion.py)

All figures are PNG; matplotlib only.
"""
import argparse
import json
from pathlib import Path

import cv2
import matplotlib
import matplotlib.ticker
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

LABELS = {'bicubic': 'Bicubic', 'lanczos': 'Lanczos', 'temporal': 'Temporal avg', 'edsr': 'EDSR',
          'edvr_vimeo': 'EDVR (Vimeo model)', 'edvr_reds': 'EDVR (REDS model)',
          'edvr_reds_static': 'EDVR static input', 'edvr_reds_noalign': 'EDVR zero offsets',
          'tecogan': 'TecoGAN (as released)', 'tecogan_phase': 'TecoGAN (phase-corrected)'}
COLORS = {'bicubic': '#8c8c8c', 'lanczos': '#b5b5b5', 'temporal': '#d9a62e', 'edsr': '#3b7dd8',
          'edvr_vimeo': '#7a4bc4', 'edvr_reds': '#d1453b', 'edvr_reds_static': '#e8918a',
          'edvr_reds_noalign': '#5aa469', 'tecogan': '#f2a7c9', 'tecogan_phase': '#c2185b'}
EXTS = {'.png', '.jpg', '.jpeg'}


def sorted_frames(folder):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in EXTS)


def curves(args):
    data = json.loads(Path(args.json).read_text(encoding='utf-8'))
    methods = [m for m in args.methods if m in data['methods']]
    clips = data['clips']
    fig, axes = plt.subplots(1, len(clips), figsize=(5.2 * len(clips), 3.6), sharey=False, constrained_layout=True)
    axes = np.atleast_1d(axes)
    for ax, clip in zip(axes, clips):
        for m in methods:
            values = data['methods'][m]['per_frame'][clip][args.metric]
            ax.plot(range(1, len(values) + 1), values, label=LABELS.get(m, m), color=COLORS.get(m), lw=1.4)
        ax.set_title(f'{data["dataset"]} clip {clip}')
        ax.set_xlabel('frame')
        ax.set_ylabel({'basicsr_rgb_psnr_db': 'PSNR (dB, RGB, no crop)', 'part1_psnr_db': 'PSNR (dB, RGB, crop 4)',
                       'lpips': 'LPIPS ↓'}.get(args.metric, args.metric))
        ax.grid(alpha=0.3)
    axes[-1].legend(fontsize=8, loc='best')
    fig.savefig(args.output, dpi=140)
    print('saved', args.output)


def profile(args):
    """Stack row ``y`` (HR px) of every frame: rows = time, columns = x in [x0, x1)."""
    columns = [('Ground truth', args.gt)] + [tuple(item.split('=', 1)) for item in args.method]
    stacks = []
    for label, folder in columns:
        files = sorted_frames(folder)
        rows = []
        for f in files:
            image = cv2.imread(str(f), cv2.IMREAD_COLOR)
            rows.append(image[args.y, args.x0:args.x1, ::-1])
        stacks.append((label, np.stack(rows)))
    n = len({s.shape for _, s in stacks})
    if n != 1:
        raise ValueError('All sequences must have the same number of frames and width')
    t, w = stacks[0][1].shape[:2]
    scale, cols = args.zoom, min(args.cols, len(stacks))
    rows = -(-len(stacks) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * w * scale / 100 + 0.6, rows * (t * scale / 100 + 0.45) + 0.5),
                             constrained_layout=True, squeeze=False)
    axes = axes.ravel()
    for ax in axes[len(stacks):]:
        ax.axis('off')
    for ax, (label, stack) in zip(axes, stacks):
        ax.imshow(np.repeat(np.repeat(stack, scale, 0), scale, 1), interpolation='nearest')
        ax.set_title(label, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0].set_ylabel('time (frames) ↓')
    fig.suptitle(f'Temporal profile: HR row y={args.y}, x∈[{args.x0},{args.x1}), {t} frames', fontsize=10)
    fig.savefig(args.output, dpi=110)
    print('saved', args.output)


def merged(paths):
    runs = [json.loads(Path(x).read_text(encoding='utf-8')) for x in paths]
    base = runs[0]
    for other in runs[1:]:
        if other['clips'] != base['clips']:
            raise ValueError('Runs cover different clips')
        base['methods'].update(other['methods'])
    return base


def tradeoff(args):
    data = merged(args.json)
    fig, ax = plt.subplots(figsize=(6.2, 4.4), constrained_layout=True)
    for m in args.methods:
        if m not in data['methods']:
            continue
        s = data['methods'][m]['mean_over_clips']
        ax.scatter(s['lpips'], s[args.psnr], s=40 + 25 * s['tlp100'], color=COLORS.get(m), alpha=0.85,
                   edgecolor='black', lw=0.5)
        ax.annotate(f'{LABELS.get(m, m)}\n(tLP {s["tlp100"]:.2f})', (s['lpips'], s[args.psnr]),
                    textcoords='offset points', xytext=(7, -4), fontsize=8)
    ax.set_xlabel('LPIPS ↓ (AlexNet v0.1)')
    ax.set_ylabel('PSNR ↑ (dB)')
    ax.set_title(f'{data["dataset"]}: accuracy vs perceptual distance\n(marker area ∝ tLP100; smaller is better)', fontsize=10)
    ax.grid(alpha=0.3)
    ax.invert_xaxis()
    fig.savefig(args.output, dpi=140)
    print('saved', args.output)


def aligned_tradeoff(args):
    """PSNR-LPIPS of EDVR / EDSR / TecoGAN with each model on the LR grid it expects, two blur kernels."""
    import json
    d = {k: json.loads(open(v, encoding='utf-8').read())['methods']
         for k, v in (('bi', args.bi), ('tg', args.tecogan), ('gc', args.gauss_center), ('bt', args.bicubic_topleft), ('bd', args.bd))}
    fig, ax = plt.subplots(figsize=(7.2, 4.6), constrained_layout=True)

    def point(run, m, filled=True):
        s = d[run][m]['mean_over_clips']
        ax.scatter(s['lpips'], s['part1_psnr_db'], s=75, color=COLORS[m] if filled else 'white', edgecolor=COLORS[m], lw=1.8, zorder=3)
        return s['lpips'], s['part1_psnr_db']
    for m in ('edsr', 'edvr_reds', 'tecogan'):
        a = point('bt' if m == 'tecogan' else 'bi', m)
        b = point('bd' if m == 'tecogan' else 'gc', m, False)
        ax.plot([a[0], b[0]], [a[1], b[1]], color=COLORS[m], lw=1, ls=':')
        name = {'edsr': 'EDSR', 'edvr_reds': 'EDVR (REDS)', 'tecogan': 'TecoGAN'}[m]
        ax.annotate(name, a, textcoords='offset points', xytext=(0, 9) if m != 'tecogan' else (-4, -17), ha='center', fontsize=9)
    x, y = point('tg', 'tecogan')
    ax.annotate('TecoGAN, REDS bicubic LR used directly\n(grid off by 1.5 px)', (x, y), textcoords='offset points', xytext=(-10, -4),
                ha='right', fontsize=9)
    t = d['bt']['tecogan']['mean_over_clips']
    ax.annotate('', (t['lpips'], t['part1_psnr_db'] - 0.15), (x, y + 0.2), arrowprops={'arrowstyle': '->', 'color': COLORS['tecogan']})
    ax.text((x + t['lpips']) / 2 + 0.004, 25, 'same model,\naligned grid: +5.5 dB', ha='right', fontsize=8.5)
    ax.set_xlabel('LPIPS ↓'), ax.set_ylabel('PSNR ↑ (dB)')
    ax.set_xlim(0.3, 0.125), ax.set_ylim(21.5, 32.3)
    ax.set_title('REDS4 with matched sampling grids: accuracy vs perception\n(filled: bicubic kernel, hollow: Gaussian σ=1.5 kernel)', fontsize=10)
    ax.grid(alpha=0.3)
    fig.savefig(args.output, dpi=150)
    print('saved', args.output)


def vimeo_gain(args):
    """Per-clip Y-PSNR gain over EDSR, binned by motion (quantile bins), mean +- standard error."""
    data = json.loads(Path(args.json).read_text(encoding='utf-8'))
    motion = json.loads(Path(args.motion).read_text(encoding='utf-8'))
    if motion['clips'] != data['clips']:
        raise ValueError('Motion file and benchmark use different clip lists')
    mag = np.array(motion[args.motion_key])
    per = {m: np.array(data['methods'][m]['per_clip']['basicsr_y_psnr_db']) for m in data['methods']}
    edges = np.quantile(mag, np.linspace(0, 1, args.bins + 1))
    which = np.clip(np.searchsorted(edges, mag, side='right') - 1, 0, args.bins - 1)
    centers = [float(np.median(mag[which == b])) for b in range(args.bins)]
    table = {'bins_lr_px': [[float(edges[b]), float(edges[b + 1])] for b in range(args.bins)],
             'median_motion_lr_px': centers, 'clips_per_bin': [int((which == b).sum()) for b in range(args.bins)],
             'gain_over_edsr_db': {}}
    fig, ax = plt.subplots(figsize=(6.6, 4.2), constrained_layout=True)
    for m in ['edvr_vimeo', 'edvr_reds', 'temporal', 'bicubic']:
        if m not in per:
            continue
        gain = per[m] - per['edsr']
        means = [float(gain[which == b].mean()) for b in range(args.bins)]
        sems = [float(gain[which == b].std(ddof=1) / np.sqrt((which == b).sum())) for b in range(args.bins)]
        table['gain_over_edsr_db'][m] = {'mean': means, 'sem': sems}
        ax.errorbar(centers, means, yerr=sems, marker='o', ms=4, capsize=3, color=COLORS.get(m), label=LABELS.get(m, m))
    ax.axhline(0, color='black', lw=0.8)
    ax.set_xscale('log')
    ticks = [t for t in (0.2, 0.3, 0.5, 1, 2, 3, 5, 10) if min(centers) / 1.5 <= t <= max(centers) * 1.5]
    ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%g'))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    span = 'im4→im1/im7' if args.motion_key == 'mean_mag_pm3_lr_px' else 'im4→im3/im5'
    ax.set_xlabel(f'clip motion: bin median of mean |DIS flow| {span} (LR px, log scale)')
    ax.set_ylabel('Y-PSNR gain over EDSR (dB)')
    ax.set_title(f'Vimeo90K-T, {len(mag)} clips in {args.bins} equal-count motion bins (mean ± s.e.)', fontsize=10)
    ax.grid(alpha=0.3, which='both')
    ax.legend(fontsize=8)
    fig.savefig(args.output, dpi=140)
    Path(args.output).with_suffix('.json').write_text(json.dumps(table, indent=1) + '\n', encoding='utf-8')
    print(json.dumps(table, indent=1))
    print('saved', args.output)


def diagram(args):
    """EDVR-L data flow with tensor shapes for one REDS window (5 x 180x320 LR frames)."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    fig, ax = plt.subplots(figsize=(15, 5.6))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 5.6)
    ax.axis('off')

    def box(x, y, w, h, title, body, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.04,rounding_size=0.12',
                                    fc=color, ec='#33404d', lw=1.2))
        ax.text(x + w / 2, y + h - 0.22, title, ha='center', va='top', fontsize=10.5, weight='bold', color='#17212d')
        ax.text(x + w / 2, y + h - 0.6, body, ha='center', va='top', fontsize=8.3, color='#2b3540', linespacing=1.35)

    def arrow(x0, y0, x1, y1, text=None, dy=0.12):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=13, lw=1.3, color='#33404d'))
        if text:
            ax.text((x0 + x1) / 2, (y0 + y1) / 2 + dy, text, ha='center', va='bottom', fontsize=7.8, color='#435163')

    box(0.15, 1.6, 1.75, 2.4, 'LR window', 'frames t−2 … t+2\n5 × 3 × 180 × 320\nRGB in [0, 1]\n\nends padded by\nreflection_circle', '#eef2f7')
    box(2.25, 1.6, 2.0, 2.4, 'Features', 'conv 3×3 → 128 ch\n5 residual blocks\n\npyramid by stride-2 conv\nL1 180×320\nL2 90×160\nL3 45×80', '#e3eefb')
    box(4.6, 1.0, 2.6, 3.6, 'PCD alignment', 'for each frame i vs. centre t:\n\nL3 → L2 → L1 (coarse to fine)\noffsets from [F_i, F_t],\nupsampled ×2 (values ×2)\nDCNv2: 8 groups × 9 points\n(dy, dx) + sigmoid mask\n\ncascading DCN at L1\n→ aligned 5 × 128 × 180 × 320', '#fdecd9')
    box(7.55, 1.0, 2.45, 3.6, 'TSA fusion', 'temporal attention:\nσ(⟨emb_i, emb_t⟩) per pixel\nweights each aligned frame\n\n1×1 conv: 640 → 128 ch\n\nspatial attention:\n2-level max/avg pyramid\nfeat · 2σ(a) + a_add', '#e5f4e3')
    box(10.35, 1.6, 2.0, 2.4, 'Reconstruct', '40 residual blocks\n(128 ch)\n\nPixelShuffle ×2 ×2\n→ conv_hr → conv_last\n3 × 720 × 1280', '#f1e6f7')
    box(12.7, 1.6, 2.15, 2.4, 'HR frame t', 'residual + bilinear ×4\nof centre LR frame\n\nclamp [0,1], ×255,\nround → uint8\n1280 × 720', '#eef2f7')
    for x0, x1 in ((1.9, 2.25), (4.25, 4.6), (7.2, 7.55), (10.0, 10.35), (12.35, 12.7)):
        arrow(x0, 2.8, x1, 2.8)
    ax.add_patch(FancyArrowPatch((1.05, 1.6), (13.75, 1.6), connectionstyle='arc3,rad=0.18', arrowstyle='-|>',
                                 mutation_scale=13, lw=1.1, ls='--', color='#7a8794'))
    ax.text(7.4, 0.25, 'centre frame t: bilinear ×4 skip connection (the network only predicts the residual)',
            ha='center', fontsize=8.3, color='#5b6875')
    ax.text(7.5, 5.3, 'EDVR-L ×4 as run in this project (official REDS checkpoint: 20.63 M parameters; Vimeo model: 7 frames)',
            ha='center', fontsize=11.5, weight='bold', color='#17212d')
    ax.text(5.9, 1.15, 'learns where to sample each\nneighbour: motion compensation\nwithout optical-flow labels',
            ha='center', va='bottom', fontsize=8, style='italic', color='#8a5a1f')
    ax.text(8.78, 1.15, 'down-weights frames and pixels\nwith no reliable match\n(e.g. occlusions)',
            ha='center', va='bottom', fontsize=8, style='italic', color='#3d6b37')
    fig.savefig(args.output, dpi=150, bbox_inches='tight')
    print('saved', args.output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)
    d = sub.add_parser('diagram')
    d.add_argument('--output', required=True)
    d.set_defaults(func=diagram)
    g = sub.add_parser('vimeo-gain')
    g.add_argument('--json', required=True, help='vimeo_benchmark.py output')
    g.add_argument('--motion', required=True, help='vimeo_motion.py output')
    g.add_argument('--motion-key', default='mean_mag_pm3_lr_px', choices=['mean_mag_pm3_lr_px', 'mean_mag_adjacent_lr_px'])
    g.add_argument('--bins', type=int, default=8)
    g.add_argument('--output', required=True)
    g.set_defaults(func=vimeo_gain)
    c = sub.add_parser('curves')
    c.add_argument('--json', required=True)
    c.add_argument('--metric', default='basicsr_rgb_psnr_db')
    c.add_argument('--methods', nargs='+', default=['bicubic', 'temporal', 'edsr', 'edvr_vimeo', 'edvr_reds'])
    c.add_argument('--output', required=True)
    c.set_defaults(func=curves)
    r = sub.add_parser('profile')
    r.add_argument('--gt', required=True)
    r.add_argument('--method', action='append', required=True, help='LABEL=frame_dir')
    r.add_argument('--y', type=int, required=True)
    r.add_argument('--x0', type=int, required=True)
    r.add_argument('--x1', type=int, required=True)
    r.add_argument('--zoom', type=int, default=2)
    r.add_argument('--cols', type=int, default=3)
    r.add_argument('--output', required=True)
    r.set_defaults(func=profile)
    al = sub.add_parser('aligned-tradeoff')
    for key in ('bi', 'tecogan', 'gauss-center', 'bicubic-topleft', 'bd'):
        al.add_argument(f'--{key}', required=True)
    al.add_argument('--output', required=True)
    al.set_defaults(func=aligned_tradeoff)
    t = sub.add_parser('tradeoff')
    t.add_argument('--json', nargs='+', required=True, help='One or more benchmark JSONs (merged)')
    t.add_argument('--psnr', default='part1_psnr_db')
    t.add_argument('--methods', nargs='+', default=['bicubic', 'temporal', 'edsr', 'edvr_vimeo', 'edvr_reds'])
    t.add_argument('--output', required=True)
    t.set_defaults(func=tradeoff)
    args = p.parse_args()
    if Path(args.output).exists():
        p.error(f'{args.output} exists; refusing to overwrite')
    args.func(args)


if __name__ == '__main__':
    main()
