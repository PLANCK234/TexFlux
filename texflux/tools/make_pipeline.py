"""Overview figure (paper Fig. 2): the setting and what the analysis finds, with real thumbnails of main-validation scene 120
(mild degradation, official Real-ESRGAN, bilinear recursive filter at a = 0.4). The energy bars in the lower row are
schematic (not measured values): they illustrate how the generated texture above the input's Nyquist frequency splits into
true texture, persistent hallucination and flicker, and what dissipation and averaging do to each part.
usage: make_pipeline.py VAL6_DIR FIG_DIR"""
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / 'eptp'))
try:  # eptp imports shared pipeline modules, one of which imports skimage metrics that this figure does not use
    import skimage.metrics  # noqa: F401
except ImportError:
    import types
    _m = types.ModuleType('skimage.metrics')
    _m.peak_signal_noise_ratio = _m.structural_similarity = None
    sys.modules['skimage'] = types.ModuleType('skimage'); sys.modules['skimage.metrics'] = _m
from eptp import flow, propagate  # noqa: E402

CLIP, GEN, A, W = '120', 'resrgan_mild', 0.4, 96
GREEN, ORANGE, RED, BLUE, GREY = '#2e9e5b', '#e08a1e', '#d1453b', '#2f6fde', '#555555'


def read_dir(d):
    return [cv2.imread(str(p)) for p in sorted(Path(d).glob('*.png'))]


def window(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    e = cv2.boxFilter((g - cv2.GaussianBlur(g, (0, 0), 1.5)) ** 2, -1, (W, W), normalize=False)
    e[:W // 2 + 8], e[-W // 2 - 8:], e[:, :W // 2 + 8], e[:, -W // 2 - 8:] = 0, 0, 0, 0
    y, x = np.unravel_index(np.argmax(e), e.shape)
    return y - W // 2, x - W // 2


def box(ax, x, y, w, h, text, color, fs=6.6, fill='#ffffff', weight='normal'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.004,rounding_size=0.012', lw=0.9, ec=color, fc=fill))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, color='#111111', weight=weight, linespacing=1.25)


def arrow(ax, x0, y0, x1, y1, color=GREY, lw=0.9):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=7, lw=lw, color=color))


def thumbs(fig, ax, imgs, x, y, w, h, dx=0.012, dy=0.035):
    """A small stack of frames, drawn back to front, in axes-fraction coordinates of ax."""
    for k, im in enumerate(imgs[::-1]):
        k = len(imgs) - 1 - k
        bb = ax.transAxes.transform([(x + k * dx, y - k * dy), (x + k * dx + w, y - k * dy + h)])
        bb = fig.transFigure.inverted().transform(bb)
        a = fig.add_axes([bb[0, 0], bb[0, 1], bb[1, 0] - bb[0, 0], bb[1, 1] - bb[0, 1]])
        a.imshow(im, interpolation='nearest'); a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values():
            sp.set_linewidth(0.5); sp.set_color('#777777')


def bars(ax, x, y, parts, label, width=0.028, scale=0.17):
    """Stacked energy bar (schematic): parts = [(value, colour)], bottom to top."""
    b = y
    for v, c in parts:
        ax.add_patch(Rectangle((x, b), width, v * scale, fc=c, ec='white', lw=0.4))
        b += v * scale
    ax.text(x + width / 2, y - 0.025, label, ha='center', va='top', fontsize=5.8, color='#222222', linespacing=1.15)


def main():
    v6, out = Path(sys.argv[1]), Path(sys.argv[2])
    gt, x, lr = read_dir(v6 / 'gt' / CLIP), read_dir(v6 / GEN / CLIP), read_dir(v6 / 'lr_mild' / CLIP)
    flows = [None] + [(flow(x[t], x[t - 1]), flow(x[t - 1], x[t])) for t in range(1, len(x))]
    s = [np.clip(np.rint(y), 0, 255).astype(np.uint8) for y in propagate(x, A, 'lin', 'plain', True, 1.0, flows=flows)]
    y0, x0 = window(gt[40])
    crop = lambda f: np.ascontiguousarray(f[y0:y0 + W, x0:x0 + W, ::-1])  # noqa: E731
    sy, sx = gt[0].shape[0] / lr[0].shape[0], gt[0].shape[1] / lr[0].shape[1]
    lrc = lambda f: cv2.resize(np.ascontiguousarray(f[int(y0 / sy):int((y0 + W) / sy), int(x0 / sx):int((x0 + W) / sx), ::-1]),  # noqa: E731
                               (W, W), interpolation=cv2.INTER_NEAREST)
    frames = (36, 40, 44)

    fig = plt.figure(figsize=(6.9, 2.75))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')

    # ---- top row: the setting -------------------------------------------------------------------------------------------
    ax.text(0.008, 0.975, '(a) Setting', fontsize=7.2, weight='bold', va='top')
    th, tw = 0.25, 0.25 * 2.75 / 6.9  # square thumbnails
    thumbs(fig, ax, [lrc(lr[t]) for t in frames], 0.012, 0.64, tw, th)
    ax.text(0.012 + tw / 2 + 0.012, 0.53, 'low-res video', ha='center', fontsize=6.2)
    arrow(ax, 0.155, 0.76, 0.185, 0.76)
    box(ax, 0.188, 0.685, 0.115, 0.15, 'per-frame\ngenerator\n(frozen)', GREY)
    arrow(ax, 0.305, 0.76, 0.335, 0.76)
    thumbs(fig, ax, [crop(x[t]) for t in frames], 0.338, 0.64, tw, th)
    ax.text(0.338 + tw / 2 + 0.012, 0.53, 'sharp, but flickers', ha='center', fontsize=6.2)
    arrow(ax, 0.483, 0.76, 0.513, 0.76)
    box(ax, 0.51, 0.665, 0.162, 0.19, 'recursive filter\nwarp the previous output\nalong the flow, then\nblend with the new frame', BLUE)
    arrow(ax, 0.668, 0.76, 0.698, 0.76)
    thumbs(fig, ax, [crop(s[t]) for t in frames], 0.701, 0.64, tw, th)
    ax.text(0.701 + tw / 2 + 0.012, 0.53, 'stable', ha='center', fontsize=6.2)
    arrow(ax, 0.845, 0.76, 0.862, 0.76)
    box(ax, 0.865, 0.79, 0.128, 0.085, 'frame differences\nsay: stable  ✓', GREEN, fs=6.0)
    box(ax, 0.865, 0.665, 0.128, 0.105, 'agreement with the\ntrue texture (γ, $E_{\\mathrm{temp}}$)\nsays: wrong  ✗', RED, fs=6.0)
    ax.plot([0.005, 0.995], [0.5, 0.5], color='#cccccc', lw=0.6)

    # ---- bottom row: what happens to the generated fine texture (schematic) ------------------------------------------
    ax.text(0.008, 0.475, '(b) What the filter does to generated fine texture (schematic)', fontsize=7.2, weight='bold', va='top')
    y = 0.11
    ax.text(0.012, 0.415, "fine texture above the input's Nyquist frequency", fontsize=6.0, color='#333333')
    bars(ax, 0.03, y, [(0.18, GREEN), (0.9, ORANGE), (0.95, RED)], 'generated', scale=0.11)
    ax.add_patch(Rectangle((0.075, 0.305), 0.012, 0.022, fc=RED, ec='none'))
    ax.text(0.092, 0.316, 'flicker', fontsize=6.0, va='center')
    ax.add_patch(Rectangle((0.075, 0.235), 0.012, 0.022, fc=ORANGE, ec='none'))
    ax.text(0.092, 0.246, 'persistent hallucination', fontsize=6.0, va='center')
    ax.add_patch(Rectangle((0.075, 0.165), 0.012, 0.022, fc=GREEN, ec='none'))
    ax.text(0.092, 0.176, r'true texture (share $\gamma$)', fontsize=6.0, va='center')
    arrow(ax, 0.218, y + 0.12, 0.238, y + 0.12)
    box(ax, 0.24, 0.25, 0.27, 0.105, 'dissipation: re-interpolation blurs coherent\ntexture, true and invented alike;\n'
        'a sharper transport keeps more of both', BLUE, fs=5.8)
    box(ax, 0.24, 0.115, 0.27, 0.105, 'averaging: blending frames cancels flicker,\nbut less than an i.i.d. model predicts,\n'
        'because generated texture is correlated in time', BLUE, fs=5.8)
    arrow(ax, 0.512, y + 0.12, 0.528, y + 0.12)
    bars(ax, 0.54, y, [(0.12, GREEN), (0.55, ORANGE), (0.25, RED)], 'bilinear', scale=0.11)
    bars(ax, 0.59, y, [(0.16, GREEN), (0.82, ORANGE), (0.25, RED)], 'sharper\ntransport', scale=0.11)
    ax.text(0.635, y + 0.12, 'what is kept is\nmostly persistent\nhallucination:\nstably wrong', fontsize=6.2, color=ORANGE,
            weight='bold', va='center')
    box(ax, 0.775, 0.06, 0.218, 0.33, "the limit\n\nwhere every frame's degradation\nerases the band or attenuates it\n"
        'below the noise, true texture and\npersistent hallucination reach the\nobservations only as a sum: no filter\n'
        'that sees only the video can keep\none and drop the other', RED, fs=5.8, fill='#fff6f5')
    fig.savefig(out / 'fig_pipeline.pdf'); fig.savefig(out / 'fig_pipeline.png', dpi=220); plt.close(fig)
    print('ok')


if __name__ == '__main__':
    main()
