"""Qualitative comparison on main-validation (val6) hard clips, our pipeline, a = 0.8: ground truth, the generator output (no
filtering) and four transports. Rows: the 96x96 crop of frame 40 with the most ground-truth high-band energy, its high band
(sigma 1.5, x4), the absolute error of that high band against the ground truth (mean in grey levels printed in the panel), and
optionally the crop's centre row over all 50 frames (time downwards; straight streaks = stable texture, jitter = flicker).
  fig_qualitative_main  scene 192 (best by the LPIPS gain of BFECC over bilinear), three rows (paper Fig. 7)
  fig_qualitative_more  scenes 120 (typical) and 096 (worst), four rows (appendix)
usage: make_qualitative.py VAL6_DIR FIG_DIR"""
import sys
from pathlib import Path

import cv2
import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / 'tools')); sys.path.insert(0, str(R / 'eptp'))
sys.path.insert(0, str(R.parent / 'generative_vsr')); sys.path.insert(0, str(R.parent / 'vsr_reproduction'))
from paperstyle import FULL, badge, clean_image_axes, plt, save  # noqa: E402
import transports_more  # noqa: E402

transports_more.install()
from eptp import flow, propagate  # noqa: E402
from benchmark import read_dir  # noqa: E402

COLS = [('ground truth', None), ('generator', None), ('bilinear', ('lin', 'plain')), ('limited BFECC', ('lin', 'bfecc')),
        ('Lanczos-4', ('lz', 'plain')), ('OGWM', ('lin', 'ogwmc'))]
A, F, W, EMAX = 0.8, 40, 96, 40


def best_window(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hp = (g - cv2.GaussianBlur(g, (0, 0), 1.5)) ** 2
    e = cv2.boxFilter(hp, -1, (W, W), normalize=False)
    e[:W // 2 + 8], e[-W // 2 - 8:], e[:, :W // 2 + 8], e[:, -W // 2 - 8:] = 0, 0, 0, 0
    y, x = np.unravel_index(np.argmax(e), e.shape)
    return y - W // 2, x - W // 2


def panels(v6, clip):
    gt = read_dir(Path(v6) / 'gt' / clip); x = read_dir(Path(v6) / 'rdgcvt_hard' / clip)
    flows = [None] + [(flow(x[t], x[t - 1]), flow(x[t - 1], x[t])) for t in range(1, len(x))]
    seqs = {COLS[0][0]: gt, COLS[1][0]: x}
    for name, spec in COLS[2:]:
        seqs[name] = [np.clip(np.rint(y), 0, 255).astype(np.uint8) for y in propagate(x, A, spec[0], spec[1], True, 1.0, flows=flows)]
    y0, x0 = best_window(gt[F])
    crops = {k: np.ascontiguousarray(s[F][y0:y0 + W, x0:x0 + W, ::-1]) for k, s in seqs.items()}
    slices = {k: np.stack([f[y0 + W // 2, x0:x0 + W, ::-1] for f in s], 0) for k, s in seqs.items()}

    def band(img):  # luma high band in grey levels
        g = cv2.cvtColor(np.ascontiguousarray(img[..., ::-1]), cv2.COLOR_BGR2GRAY).astype(np.float32)
        return g - cv2.GaussianBlur(g, (0, 0), 1.5)
    highs = {k: np.clip(0.5 + 4 * band(c) / 255, 0, 1) for k, c in crops.items()}
    errs = {k: np.abs(band(c) - band(crops[COLS[0][0]])) for k, c in crops.items()}
    return crops, highs, slices, errs


def figure(v6, clips, out, title, xt=True):
    rows = ['crop', 'high', 'err'] + (['xt'] if xt else [])
    ratios = {'crop': 96, 'high': 96, 'err': 96, 'xt': 50}
    K, n = len(rows), len(COLS)
    w = FULL; cell = (w - 0.02) / n
    h = sum(ratios[r] / 96 * cell for r in rows) * len(clips) + 0.18 + 0.08 * (len(clips) - 1)
    fig, axs = plt.subplots(K * len(clips), n, figsize=(w, h), gridspec_kw={'height_ratios': [ratios[r] for r in rows] * len(clips)})
    label = {'crop': f'frame {F}', 'high': 'high band ×4', 'err': '|error| of high band', 'xt': 'x–t slice'}
    for ci, (clip, tag) in enumerate(clips):
        crops, highs, slices, errs = panels(v6, clip)
        for c, (name, _) in enumerate(COLS):
            for ri, row in enumerate(rows):
                ax = axs[K * ci + ri, c]; clean_image_axes(ax)
                if row == 'crop':
                    ax.imshow(crops[name], interpolation='nearest')
                elif row == 'high':
                    ax.imshow(highs[name], cmap='gray', vmin=0, vmax=1, interpolation='nearest')
                elif row == 'err':
                    if c == 0:  # the ground truth has no error: show the colour scale instead of a black square
                        ax.axis('off')
                        cax = ax.inset_axes([0.42, 0.08, 0.13, 0.84])
                        cb = fig.colorbar(plt.cm.ScalarMappable(cmap='inferno', norm=plt.Normalize(0, EMAX)), cax=cax)
                        cb.set_ticks([0, EMAX // 2, EMAX]); cb.ax.tick_params(labelsize=6, length=2, width=0.5)
                        cb.outline.set_linewidth(0.4)
                        ax.text(0.33, 0.5, 'grey levels', rotation=90, transform=ax.transAxes, ha='center', va='center', fontsize=6)
                        continue
                    ax.imshow(errs[name], cmap='inferno', vmin=0, vmax=EMAX, interpolation='nearest')
                    badge(ax, f'{errs[name].mean():.1f}', loc='br')
                else:
                    ax.imshow(slices[name], interpolation='nearest', aspect='auto')
                if c == 0 and not (row == 'err'):
                    badge(ax, label[row] if not (row == 'crop' and len(clips) > 1) else f'scene {clip} ({tag})', loc='tl')
                elif c == 1 and row == 'err':
                    badge(ax, label['err'], loc='tl')
            if ci == 0:
                axs[0, c].set_title(name, fontsize=7.5)
    fig.subplots_adjust(left=0.003, right=0.997, top=1 - 0.17 / h, bottom=0.004, wspace=0.03, hspace=0.04)
    save(fig, out, title, dpi=250)


def main():
    v6, out = sys.argv[1], Path(sys.argv[2])
    figure(v6, [('192', 'best')], out, 'fig_qualitative_main', xt=False)
    figure(v6, [('120', 'typical'), ('096', 'worst')], out, 'fig_qualitative_more')
    print('ok')


if __name__ == '__main__':
    main()
