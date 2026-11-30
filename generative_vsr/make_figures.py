"""Generative VSR figures (local, matplotlib + OpenCV): patch comparisons on REDS4 and on the wild clips, PSNR-LPIPS plot with controls.

Run inside generative_vsr/ after the raw JSON and key frames are in local_results/. Panels print their own ROI; patches are nearest x3.
"""
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent
RES, FIG, P2 = ROOT / 'local_results', ROOT / 'figures', ROOT.parent / 'vsr_reproduction' / 'local_results' / 'frames'
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e1e0d9'


def read(path):
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(path)
    return img


def highpass(img, sigma):
    img = img.astype(np.float32)
    return img - cv2.GaussianBlur(img, (0, 0), sigma)


def fuse(structure, detail, sigma, gain):  # same as fuse.py with temporal=0 (that module needs scikit-image)
    return np.clip(np.rint(structure + gain * (highpass(detail, sigma) - highpass(structure, sigma))), 0, 255).astype(np.uint8)


def patches(columns, rois, output, title):
    fig, axes = plt.subplots(len(rois), len(columns), figsize=(2.35 * len(columns), 1.75 * len(rois) + 0.35),
                             constrained_layout=True, squeeze=False)
    for r, (x, y, w, h) in enumerate(rois):
        for c, (name, img) in enumerate(columns):
            ax = axes[r, c]
            ax.imshow(cv2.resize(img[y:y + h, x:x + w, ::-1], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST))
            ax.set_xticks([]), ax.set_yticks([])
            if r == 0:
                ax.set_title(name, fontsize=9, color=INK)
            if c == 0:
                ax.set_ylabel(f'x={x}, y={y}\n{w}x{h} px', fontsize=7, color=MUTED)
    fig.suptitle(title, fontsize=10, color=INK)
    fig.savefig(output, dpi=150)
    plt.close(fig)
    print('saved', output)


def reds(clip, rois):
    gt, edvr = read(RES / f'reds4/gt_{clip}.png'), read(P2 / f'reds4/{clip}/edvr_reds/000051.png')
    star, lora = (read(RES / f'reds4/{m}/{clip}/000051.png') for m in ('star', 'star_lora'))
    lr = cv2.resize(read(RES / f'reds4/lr_{clip}.png'), (1280, 720), interpolation=cv2.INTER_CUBIC)
    patches([('Ground truth', gt), ('Bicubic', lr), ('EDVR (REDS)', edvr), ('STAR', star), ('STAR + LoRA', lora),
             ('Fusion: EDVR + STAR', fuse(edvr, star, 0.7, 0.8)), ('Fusion: EDVR + LoRA', fuse(edvr, lora, 0.7, 0.8))],
            rois, FIG / f'reds4_{clip}_frame51.png', f'REDS4 clip {clip}, frame 51')


def wild(clip, rois):
    k = 15
    lr = read(sorted((RES / f'wild/wild_lr/{clip}').glob('*.png'))[k])
    edvr = read(sorted((RES / f'wild/wild_edvr/{clip}').glob('*.png'))[k])
    star, lora = (read(RES / f'wild/{m}/{clip}/{k + 1:06d}.png') for m in ('wild_star', 'wild_lora'))
    patches([('Bicubic', cv2.resize(lr, (1280, 720), interpolation=cv2.INTER_CUBIC)), ('EDVR (REDS)', edvr), ('STAR', star),
             ('STAR + LoRA', lora), ('Real-ESRGAN', read(RES / f'wild/wild_resrgan/{clip}/{k + 1:06d}.png')), ('Fusion: EDVR + STAR', fuse(edvr, star, 0.7, 0.8))],
            rois, FIG / f'wild_{clip}_frame16.png', f'Wild clip "{clip}", real 320x180 centre crop x4 (no ground truth)')


def wild_matched(clip, rois):
    """Same crops as wild(): the models trained on degraded data, next to the untrained ones."""
    k = 15
    lr = read(sorted((RES / f'wild/wild_lr/{clip}').glob('*.png'))[k])
    at = lambda m: read(RES / f'wild/{m}/{clip}/{k + 1:06d}.png')  # noqa: E731
    patches([('Bicubic', cv2.resize(lr, (1280, 720), interpolation=cv2.INTER_CUBIC)), ('EDVR, fine-tuned', at('wild_ftedvr')),
             ('Real-ESRGAN', at('wild_resrgan')), ('Real-ESRGAN, fine-tuned', at('wild_ftrrdb')), ('STAR', at('wild_star')),
             ('STAR + LoRA A', at('wild_lora')), ('STAR + LoRA C', at('wild_lora_c'))],
            rois, FIG / f'wild_{clip}_matched_frame16.png', f'Wild clip "{clip}", real 320x180 centre crop x4 (no ground truth)')


def wild_rdg(clip, rois):
    """Same crops as wild(): RDG (leak-free restorer, seed 0) next to its parts and the matched Real-ESRGAN (WILD_RDG_PREDICTION.md)."""
    k = 15
    lr = read(sorted((RES / f'wild/wild_lr/{clip}').glob('*.png'))[k])
    at = lambda m: read(RES / f'wild/{m}/{clip}/{k + 1:06d}.png')  # noqa: E731
    patches([('Bicubic', cv2.resize(lr, (1280, 720), interpolation=cv2.INTER_CUBIC)), ('EDVR-V, fine-tuned', at('wild_ftedvrv')),
             ('Real-ESRGAN, fine-tuned', at('wild_ftrrdb')), ('RDG-CV (ours)', at('wild_rdgcv')), ('RDG-CV-T (ours)', at('wild_rdgcvt')),
             ('STAR + LoRA C', at('wild_lora_c'))],
            rois, FIG / f'wild_{clip}_rdg_frame16.png', f'Wild clip "{clip}", real 320x180 centre crop x4 (no ground truth)')


def tradeoff():
    m = {}
    for f in ('reds4_part3', 'reds4_lora', 'reds4_blur'):
        m.update(json.loads((RES / f'raw/{f}.json').read_text())['methods'])
    groups = [('Reference and controls without STAR', '#8a8984', 's',
               [('edvr', 'EDVR', (9, -3)), ('edvr_usm', 'EDVR + unsharp', (-9, -14)), ('edvr_noise', 'EDVR + noise (σ=3)', (-4, 9))]),
              ('STAR and its variants', '#2a78d6', 'o',
               [('star', 'STAR', (9, -3)), ('star_lora', 'STAR + LoRA', (9, -3)), ('star_bp5', 'STAR + back-projection', (9, -3)),
                ('star_blur1', 'STAR, blurred σ=1', (9, -3)), ('star_blur1.5', 'STAR, blurred σ=1.5', (9, 6))]),
              ('EDVR + high frequencies of STAR', '#eb6834', 'D',
               [('fuse_balanced', 'fusion, gain 0.6', (-9, 6)), ('fuse_perceptual', 'fusion, gain 0.8', (-9, -12)),
                ('fuse_stable', 'fusion + temporal filter', (-9, -5)), ('fuselora_perceptual', 'fusion with LoRA', (-9, -3))])]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6), constrained_layout=True)
    for zoom, ax in enumerate(axes):
        for label, color, marker, points in groups:
            xy = [(m[n]['mean_over_clips']['lpips'], m[n]['mean_over_clips']['part1_psnr_db'], t, off) for n, t, off in points]
            ax.scatter([v[0] for v in xy], [v[1] for v in xy], s=62, color=color, marker=marker, label=label, edgecolor='white', lw=1.2,
                       zorder=3)
            for x, y, text, off in xy:
                crowded = y > 29
                if crowded != bool(zoom):
                    continue
                ax.annotate(text, (x, y), textcoords='offset points', xytext=off, ha='left' if off[0] > 0 else 'right', fontsize=8,
                            color=MUTED)
        ax.set_xlabel('LPIPS (lower is better, axis reversed)', color=MUTED), ax.set_ylabel('PSNR (dB)', color=MUTED)
        ax.grid(color=GRID, lw=0.7), ax.set_axisbelow(True)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
    axes[0].set_xlim(0.43, 0.125), axes[0].set_ylim(21.4, 32.4)
    axes[1].set_xlim(0.202, 0.145), axes[1].set_ylim(28.9, 31.8)
    axes[0].set_title('All methods', fontsize=10, color=INK), axes[1].set_title('Zoom on the upper right', fontsize=10, color=INK)
    axes[0].legend(fontsize=8, loc='upper left', frameon=False)
    fig.suptitle('REDS4: accuracy and perceptual distance of generative VSR methods', fontsize=10.5, color=INK)
    fig.savefig(FIG / 'reds4_tradeoff_part3.png', dpi=150)
    print('saved tradeoff')


def degraded(level, rows):
    """rows: (clip, (x, y, w, h)); frame 16 of the synthetic degradation experiment."""
    d, dn = RES / 'degraded', {'mild': (3, 'dn'), 'hard': (5, 'h5')}[level]
    fig, axes = plt.subplots(len(rows), 7, figsize=(2.35 * 7, 1.75 * len(rows) + 0.35), constrained_layout=True, squeeze=False)
    for r, (clip, (x, y, w, h)) in enumerate(rows):
        cols = [('Ground truth', f'gt/{clip}/00000015.png'), ('Bicubic', f'sr_{level}/{clip}/bicubic/000016.png'),
                ('EDVR (REDS)', f'sr_{level}/{clip}/edvr_reds/000016.png'), (f'NLM (h={dn[0]}) + EDVR', f'sr_{level}_{dn[1]}/{clip}/edvr_reds/000016.png'),
                ('STAR', f'star_{level}/{clip}/000016.png'), ('STAR + LoRA', f'star_lora_{level}/{clip}/000016.png'),
                ('Real-ESRGAN', f'resrgan_{level}/{clip}/000016.png')]
        for c, (name, path) in enumerate(cols):
            ax, img = axes[r, c], read(d / path)
            ax.imshow(cv2.resize(img[y:y + h, x:x + w, ::-1], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST))
            ax.set_xticks([]), ax.set_yticks([])
            if r == 0:
                ax.set_title(name, fontsize=9, color=INK)
            if c == 0:
                ax.set_ylabel(f'{clip} x={x}, y={y}', fontsize=7, color=MUTED)
    fig.suptitle(f'Synthetic degradation "{level}", frame 16', fontsize=10, color=INK)
    fig.savefig(FIG / f'degraded_{level}_frame16.png', dpi=150)
    plt.close(fig)
    print('saved degraded', level)


def bands():
    """Agreement with the ground truth per frequency band, for the three kinds of input (band_analysis.py)."""
    style = {'faithful': ('EDVR', INK, '-', 'o'), 'star': ('STAR', '#2a78d6', '-', 'o'), 'star_lora': ('STAR + LoRA', '#eb6834', '--', 's'),
             'resrgan': ('Real-ESRGAN', '#1baf7a', ':', 'D')}
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.7), constrained_layout=True, sharey=True)
    for ax, (f, title) in zip(axes, (('band_reds4', 'Clean bicubic input'), ('band_mild', 'Mild degradation'), ('band_hard', 'Hard degradation'))):
        rep = json.loads((RES / f'raw/{f}.json').read_text())
        x = np.array(rep['band_upper_edges_cycles_per_px']) - 0.5 / 32
        m = rep['methods']
        for n, (label, color, ls, marker) in style.items():
            y = m['star']['frc_faithful'] if n == 'faithful' else m[n]['frc'] if n in m else None
            if y is not None:
                ax.plot(x, y, ls=ls, color=color, marker=marker, ms=4, lw=2, label=label, markeredgecolor='white', markeredgewidth=0.6)
        ax.axvline(0.125, color=MUTED, lw=0.9, ls=(0, (3, 3)))
        if ax is axes[0]:
            ax.text(0.120, 0.04, 'LR Nyquist', fontsize=8, color=MUTED, ha='right')
        ax.set_title(title, fontsize=10, color=INK), ax.set_xlabel('Frequency (cycles per HR pixel)', color=MUTED)
        ax.grid(color=GRID, lw=0.7), ax.set_axisbelow(True)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel('Correlation with ground truth (FRC)', color=MUTED)
    axes[1].legend(fontsize=8, frameon=False, loc='upper right', bbox_to_anchor=(1.0, 0.87))
    fig.suptitle('Which frequencies match the ground truth?', fontsize=10.5, color=INK)
    fig.savefig(FIG / 'band_frc.png', dpi=150)
    plt.close(fig)
    print('saved bands')


def matched_patches(clip, roi):
    """Rows = degradation levels, columns = models; frame 16, same crop everywhere."""
    d, (x, y, w, h) = RES / 'degraded', roi
    levels = ('mild', 'hard', 'unseen')
    fig, axes = plt.subplots(3, 7, figsize=(2.35 * 7, 1.75 * 3 + 0.35), constrained_layout=True, squeeze=False)
    for r, lv in enumerate(levels):
        cols = [('Ground truth', f'gt/{clip}/00000015.png'), ('EDVR', f'sr_{lv}/{clip}/edvr_reds/000016.png'),
                ('EDVR, fine-tuned', f'ftedvr_{lv}/{clip}/000016.png'), ('Real-ESRGAN', f'resrgan_{lv}/{clip}/000016.png'),
                ('Real-ESRGAN, fine-tuned', f'ftrrdb_{lv}/{clip}/000016.png'), ('STAR', f'star_{lv}/{clip}/000016.png'),
                ('STAR + LoRA C', f'lora_c_{lv}/{clip}/000016.png')]
        for c, (name, path) in enumerate(cols):
            ax, img = axes[r, c], read(d / path)
            ax.imshow(cv2.resize(img[y:y + h, x:x + w, ::-1], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST))
            ax.set_xticks([]), ax.set_yticks([])
            if r == 0:
                ax.set_title(name, fontsize=9, color=INK)
            if c == 0:
                ax.set_ylabel(lv, fontsize=9, color=MUTED)
    fig.suptitle(f'Clip {clip}, frame 16, x={x}, y={y}', fontsize=10, color=INK)
    fig.savefig(FIG / f'matched_{clip}_frame16.png', dpi=150)
    plt.close(fig)
    print('saved matched patches', clip)


def matched():
    """Regression / GAN / diffusion trained on the same degradations: PSNR-LPIPS and warping error, with the fusion sweeps."""
    s = json.loads((ROOT / 'metrics/summary.json').read_text(encoding='utf-8'))['matched']
    gt_warp = json.loads((RES / 'raw/deg3_mild.json').read_text())['methods']['gt']['mean_over_clips']['warp_error']
    points = [('edvr', 'EDVR', '#8a8984', 'o', False), ('ftedvr', 'EDVR, fine-tuned', '#8a8984', 'o', True), ('resrgan', 'Real-ESRGAN', '#1baf7a', 'D', False),
              ('ftrrdb', 'Real-ESRGAN, fine-tuned', '#1baf7a', 'D', True), ('star', 'STAR', '#2a78d6', 's', False), ('lora_c', 'STAR + LoRA C', '#eb6834', '^', True)]
    sweeps = [('lora_c', '#eb6834', 'f_lora_c_{}'), ('star', '#2a78d6', 'f_star_s2_{}'), ('ftrrdb', '#1baf7a', 'f_ftrrdb_{}')]
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 7.0), constrained_layout=True)
    for col, (lv, title) in enumerate((('mild', 'Mild (training family)'), ('hard', 'Hard (training family)'), ('unseen', 'Unseen operators'))):
        for row, (key, label) in enumerate((('part1_psnr_db', 'PSNR (dB)'), ('warp_error', 'Warping error'))):
            ax = axes[row, col]
            for n, color, pat in sweeps:
                names = [pat.format(g) for g in (1, 2, 4, 8) if pat.format(g) in s[lv]]
                if len(names) > 1:
                    ax.plot([s[lv][k]['lpips'] for k in names], [s[lv][k][key] for k in names], color=color, lw=1.4, ls=(0, (3, 2)), marker='.', ms=5, zorder=2)
            for n, text, color, marker, filled in points:
                v = s[lv][n]
                ax.scatter(v['lpips'], v[key], s=62, marker=marker, facecolor=color if filled else 'white', edgecolor=color if not filled else 'white', lw=1.4 if not filled else 1.0,
                           label=text, zorder=3)
            if row:
                ax.axhline(gt_warp, color=MUTED, lw=0.9, ls=(0, (1, 2)))
                ax.text(0.01, gt_warp, 'ground truth', transform=ax.get_yaxis_transform(), fontsize=7.5, color=MUTED, ha='left', va='bottom')
                ax.set_xlabel('LPIPS (lower is better, axis reversed)', color=MUTED)
            else:
                ax.set_title(title, fontsize=10, color=INK)
            if col == 0:
                ax.set_ylabel(label, color=MUTED)
            ax.invert_xaxis(), ax.grid(color=GRID, lw=0.7), ax.set_axisbelow(True)
            for side in ('top', 'right'):
                ax.spines[side].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    handles.append(Line2D([], [], color=MUTED, lw=1.4, ls=(0, (3, 2)), marker='.'))
    labels.append('fine-tuned EDVR low freq. + high freq. of that model, σ = 1, 2, 4, 8')
    fig.legend(handles, labels, loc='outside lower center', ncol=4, fontsize=8, frameon=False)
    fig.suptitle('Matched-degradation comparison (REDS4, 3 clips x 32 frames)', fontsize=10.5, color=INK)
    fig.savefig(FIG / 'matched_tradeoff.png', dpi=150)
    plt.close(fig)
    print('saved matched')


def rdg_validation(prefix, title, out, points=None):
    """Pre-registered validation of RDG (val2: REDS val frames 80-87; val3: frames 0-7): PSNR and warping error against LPIPS."""
    points = points or [('ftedvr', 'EDVR, fine-tuned', '#8a8984', 'o'), ('ftrrdb', 'Real-ESRGAN, fine-tuned', '#1baf7a', 'D'),
                        ('star', 'STAR (official)', '#2a78d6', 's'), ('lorac', 'STAR + LoRA C', '#eb6834', '^'),
                        ('rdgc', 'RDG-C (ours)', '#6250d6', '*'), ('rdgct', 'RDG-C-T (ours)', '#6250d6', 'P')]
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 7.0), constrained_layout=True)
    for col, (lv, sub) in enumerate((('mild', 'Mild'), ('hard', 'Hard'), ('unseen', 'Unseen operators'))):
        m = json.loads((RES / f'raw/{prefix}_eval_{lv}.json').read_text(encoding='utf-8'))['methods']
        for row, (key, label) in enumerate((('part1_psnr_db', 'PSNR (dB)'), ('warp_error', 'Warping error'))):
            ax = axes[row, col]
            for n, text, color, marker in points:
                if n not in m:
                    continue
                v = m[n]['mean_over_clips']
                ours = 'ours' in text
                ax.scatter(v['lpips'], v[key], s=150 if marker == '*' else 70, marker=marker, facecolor=color, edgecolor='white', lw=1.0, label=text, zorder=3 + ours)
                if ours:
                    off, ha = ((-6, 5), 'right') if marker == 'X' else ((6, 4 if marker == '*' else -10), 'left')
                    ax.annotate(text.split(' (')[0], (v['lpips'], v[key]), xytext=off, textcoords='offset points', fontsize=7.5, color=INK, ha=ha)
            if row:
                ax.set_xlabel('LPIPS (lower is better, axis reversed)', color=MUTED)
            else:
                ax.set_title(sub, fontsize=10, color=INK)
            if col == 0:
                ax.set_ylabel(label + (' (higher is better)' if row == 0 else ' (lower is steadier)'), color=MUTED)
            ax.margins(x=0.14, y=0.08), ax.invert_xaxis(), ax.grid(color=GRID, lw=0.7), ax.set_axisbelow(True)
            for side in ('top', 'right'):
                ax.spines[side].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=len(labels), fontsize=8, frameon=False)
    fig.suptitle(title, fontsize=10.5, color=INK)
    fig.savefig(FIG / out, dpi=150)
    plt.close(fig)
    print('saved', out)


if __name__ == '__main__':
    FIG.mkdir(exist_ok=True)
    if (RES / 'raw/val2_eval_mild.json').exists():
        rdg_validation('val2', 'Pre-registered validation 2: REDS val, 30 clips x 8 frames (frames 80-87), never evaluated before', 'rdg_val2.png')
    if (RES / 'raw/val3_eval_mild.json').exists():
        rdg_validation('val3', 'Pre-registered validation 3: restorer never trained on REDS, seed 0 (REDS val frames 0-7, never evaluated before)',
                       'rdg_val3.png', [('ftedvrv', 'EDVR-V, fine-tuned', '#8a8984', 'o'), ('ftrrdb', 'Real-ESRGAN, fine-tuned', '#1baf7a', 'D'),
                                        ('star', 'STAR (official)', '#2a78d6', 's'), ('rdgcv', 'RDG-CV (ours)', '#6250d6', '*'),
                                        ('rdgcvt', 'RDG-CV-T (ours)', '#6250d6', 'P')])
    if (RES / 'raw/val4_eval_mild.json').exists():
        rdg_validation('val4', 'Pre-registered validation 4: RDG-S (temporal filter a=0.4) vs diffusion VSR, seed 0 (REDS val frames 20-27)',
                       'rdg_val4.png', [('ftedvrv', 'EDVR-V, fine-tuned', '#8a8984', 'o'), ('ftrrdb', 'Real-ESRGAN, fine-tuned', '#1baf7a', 'D'),
                                        ('star', 'STAR (official)', '#2a78d6', 's'), ('lorac', 'STAR + LoRA C', '#eb6834', '^'),
                                        ('rdgcvt', 'RDG-CV-T (ours)', '#6250d6', 'P'), ('rdgs', 'RDG-S (ours)', '#6250d6', 'X')])
    reds('011', [(1000, 260, 200, 140), (440, 200, 220, 160)])
    reds('000', [(520, 250, 220, 150), (900, 420, 220, 150)])
    wild('day', [(980, 360, 260, 180), (190, 370, 260, 180)])
    wild('night', [(640, 180, 260, 180), (940, 0, 260, 180)])
    wild_matched('day', [(980, 360, 260, 180), (190, 370, 260, 180)])
    wild_matched('night', [(640, 180, 260, 180), (940, 0, 260, 180)])
    if (RES / 'wild/wild_rdgcvt').exists():
        wild_rdg('day', [(980, 360, 260, 180), (190, 370, 260, 180)])
        wild_rdg('night', [(640, 180, 260, 180), (940, 0, 260, 180)])
    if (RES / 'raw/reds4_blur.json').exists():
        tradeoff()
    if (RES / 'degraded').exists():
        for lv in ('mild', 'hard'):
            degraded(lv, [('011', (1000, 260, 200, 140)), ('000', (520, 250, 200, 140)), ('015', (500, 300, 200, 140))])
        bands()
        matched()
        for c, roi in (('011', (1000, 260, 200, 140)), ('000', (520, 250, 200, 140)), ('015', (500, 300, 200, 140))):
            matched_patches(c, roi)
