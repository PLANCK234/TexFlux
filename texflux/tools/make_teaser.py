"""Teaser (Fig. 1): stable hallucination on validation clip 120, mild degradation, official Real-ESRGAN.
Columns: ground truth, the per-frame generator, and the generator after the flow-guided recursive filter (bilinear, a = 0.4).
Rows: the 96x96 crop of frame 40 with the most ground-truth high-band energy, its high band (sigma 1.5, x4) and the crop's centre
row over all 50 frames (time downwards). Straight streaks = stable texture; jitter = flicker.
usage: make_teaser.py VAL6_DIR FIG_DIR"""
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / 'eptp'))
try:  # eptp imports the shared pipeline modules, one of which imports skimage metrics that this figure does not use
    import skimage.metrics  # noqa: F401
except ImportError:
    import types
    _m = types.ModuleType('skimage.metrics')
    _m.peak_signal_noise_ratio = _m.structural_similarity = None
    sys.modules['skimage'] = types.ModuleType('skimage'); sys.modules['skimage.metrics'] = _m
from eptp import flow, propagate  # noqa: E402

F, W = 40, 96  # as in make_qualitative.py


def read_dir(d):
    return [cv2.imread(str(p)) for p in sorted(Path(d).glob('*.png'))]


def best_window(img):  # same rule as make_qualitative.py
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hp = (g - cv2.GaussianBlur(g, (0, 0), 1.5)) ** 2
    e = cv2.boxFilter(hp, -1, (W, W), normalize=False)
    e[:W // 2 + 8], e[-W // 2 - 8:], e[:, :W // 2 + 8], e[:, -W // 2 - 8:] = 0, 0, 0, 0
    y, x = np.unravel_index(np.argmax(e), e.shape)
    return y - W // 2, x - W // 2

CLIP, GEN, A = '120', 'resrgan_mild', 0.4  # teaser: mild degradation and the motivating pipeline's weight
COLS = ['ground truth', 'generator (per frame)', '+ recursive filter']


def main():
    v6, out = Path(sys.argv[1]), Path(sys.argv[2])
    gt = read_dir(v6 / 'gt' / CLIP); x = read_dir(v6 / GEN / CLIP)
    flows = [None] + [(flow(x[t], x[t - 1]), flow(x[t - 1], x[t])) for t in range(1, len(x))]
    filt = [np.clip(np.rint(y), 0, 255).astype(np.uint8) for y in propagate(x, A, 'lin', 'plain', True, 1.0, flows=flows)]
    seqs = dict(zip(COLS, (gt, x, filt)))
    y0, x0 = best_window(gt[F])
    crops = {k: s[F][y0:y0 + W, x0:x0 + W, ::-1] for k, s in seqs.items()}
    slices = {k: np.stack([f[y0 + W // 2, x0:x0 + W, ::-1] for f in s], 0) for k, s in seqs.items()}

    def hp(img):
        g = cv2.cvtColor(np.ascontiguousarray(img[..., ::-1]), cv2.COLOR_BGR2GRAY).astype(np.float32)
        return np.clip(0.5 + 4 * (g - cv2.GaussianBlur(g, (0, 0), 1.5)) / 255, 0, 1)

    fig, axs = plt.subplots(3, 3, figsize=(3.3, 3.25), gridspec_kw={'height_ratios': [96, 96, 50]})
    for c, name in enumerate(COLS):
        axs[0, c].imshow(crops[name], interpolation='nearest')
        axs[1, c].imshow(hp(crops[name]), cmap='gray', vmin=0, vmax=1, interpolation='nearest')
        axs[2, c].imshow(slices[name], interpolation='nearest', aspect='auto')
        axs[0, c].set_title(name, fontsize=6.5)
        for ax in axs[:, c]:
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(0.4); sp.set_color('#888888')
    for r, lab in enumerate(['frame 40', 'high band ×4', 'x–t slice']):
        axs[r, 0].set_ylabel(lab, fontsize=6.5)
    fig.subplots_adjust(left=0.07, right=0.995, top=0.94, bottom=0.01, wspace=0.04, hspace=0.06)
    fig.savefig(out / 'fig_teaser.pdf', dpi=300); fig.savefig(out / 'fig_teaser.png', dpi=200); plt.close(fig)
    print('ok')


if __name__ == '__main__':
    main()
