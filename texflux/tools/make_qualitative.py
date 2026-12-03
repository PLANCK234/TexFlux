"""Qualitative figure (review 4.3): local crops and space-time slices for GT, the generator output (no propagation) and the
transports at a = 0.8, on validation-6 hard clips chosen by the per-clip LPIPS gain of B over L (best / typical / worst).
Crop: the 96x96 window of frame 40 with the highest ground-truth sigma-1.5 high-band energy. Space-time slice: the crop's centre
row over all 50 frames (time runs downwards); straight, sharp streaks = stable texture, blur = dissipation, jitter = flicker.
usage: make_qualitative.py VAL6_DIR FIG_DIR"""
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / 'eptp')); sys.path.insert(0, str(R.parent / 'generative_vsr')); sys.path.insert(0, str(R.parent / 'vsr_reproduction'))
import transports_more  # noqa: E402

transports_more.install()
from eptp import flow, propagate  # noqa: E402
from benchmark import read_dir  # noqa: E402

COLS = [('GT', None), ('generator', None), ('bilinear', ('lin', 'plain')), ('limited BFECC', ('lin', 'bfecc')),
        ('Lanczos-4', ('lz', 'plain')), ('OGWM', ('lin', 'ogwmc'))]
A, F, W = 0.8, 40, 96


def best_window(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hp = (g - cv2.GaussianBlur(g, (0, 0), 1.5)) ** 2
    e = cv2.boxFilter(hp, -1, (W, W), normalize=False)
    h, w = g.shape
    e[:W // 2 + 8], e[-W // 2 - 8:], e[:, :W // 2 + 8], e[:, -W // 2 - 8:] = 0, 0, 0, 0
    y, x = np.unravel_index(np.argmax(e), e.shape)
    return y - W // 2, x - W // 2


def panels(v6, clip):
    gt = read_dir(Path(v6) / 'gt' / clip); x = read_dir(Path(v6) / 'rdgcvt_hard' / clip)
    flows = [None] + [(flow(x[t], x[t - 1]), flow(x[t - 1], x[t])) for t in range(1, len(x))]
    seqs = {'GT': gt, 'generator': x}
    for name, spec in COLS[2:]:
        seqs[name] = [np.clip(np.rint(y), 0, 255).astype(np.uint8)
                      for y in propagate(x, A, spec[0], spec[1], True, 1.0, flows=flows)]
    y0, x0 = best_window(gt[F])
    crops = {k: s[F][y0:y0 + W, x0:x0 + W, ::-1] for k, s in seqs.items()}
    slices = {k: np.stack([f[y0 + W // 2, x0:x0 + W, ::-1] for f in s], 0) for k, s in seqs.items()}

    def hp(img):
        g = cv2.cvtColor(np.ascontiguousarray(img[..., ::-1]), cv2.COLOR_BGR2GRAY).astype(np.float32)
        return np.clip(0.5 + 4 * (g - cv2.GaussianBlur(g, (0, 0), 1.5)) / 255, 0, 1)
    highs = {k: hp(c) for k, c in crops.items()}

    def band(img):  # luma high band in grey levels
        g = cv2.cvtColor(np.ascontiguousarray(img[..., ::-1]), cv2.COLOR_BGR2GRAY).astype(np.float32)
        return g - cv2.GaussianBlur(g, (0, 0), 1.5)
    errs = {k: np.abs(band(c) - band(crops['GT'])) for k, c in crops.items()}
    return crops, highs, slices, errs


def figure(v6, clips, out, title):
    K = 4
    fig, axs = plt.subplots(K * len(clips), len(COLS), figsize=(6.9, 4.6 * len(clips)),
                            gridspec_kw={'height_ratios': [96, 96, 96, 50] * len(clips)})
    for r, (clip, label) in enumerate(clips):
        crops, highs, slices, errs = panels(v6, clip)
        for c, (name, _) in enumerate(COLS):
            a1, a3, a4, a2 = axs[K * r, c], axs[K * r + 1, c], axs[K * r + 2, c], axs[K * r + 3, c]
            a1.imshow(crops[name], interpolation='nearest'); a2.imshow(slices[name], interpolation='nearest', aspect='auto')
            a3.imshow(highs[name], cmap='gray', vmin=0, vmax=1, interpolation='nearest')
            a4.imshow(errs[name], cmap='inferno', vmin=0, vmax=40, interpolation='nearest')
            if name != 'GT':
                a4.text(3, 90, f'{errs[name].mean():.1f}', color='white', fontsize=6.5, va='bottom')
            for ax in (a1, a2, a3, a4):
                ax.set_xticks([]); ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_linewidth(0.4); sp.set_color('#888888')
            if r == 0:
                a1.set_title(name, fontsize=7.5, fontweight='normal')
        axs[K * r, 0].set_ylabel(f'{label}\nclip {clip}', fontsize=7)
        axs[K * r + 1, 0].set_ylabel('high band ×4', fontsize=7)
        axs[K * r + 2, 0].set_ylabel('|error| of\nhigh band', fontsize=7)
        axs[K * r + 3, 0].set_ylabel('x–t slice', fontsize=7)
    fig.subplots_adjust(left=0.07, right=0.995, top=0.95 if len(clips) == 1 else 0.97, bottom=0.01, wspace=0.04, hspace=0.06)
    fig.savefig(out / f'{title}.pdf', dpi=300); fig.savefig(out / f'{title}.png', dpi=200); plt.close(fig)


def main():
    v6, out = sys.argv[1], Path(sys.argv[2])
    figure(v6, [('120', 'typical')], out, 'fig_qualitative_typical')
    figure(v6, [('192', 'best'), ('096', 'worst')], out, 'fig_qualitative_best_worst')
    print('ok')


if __name__ == '__main__':
    main()
