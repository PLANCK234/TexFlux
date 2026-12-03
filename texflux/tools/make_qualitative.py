"""Qualitative comparison on main-validation (val6) hard clips, our pipeline, a = 0.8: ground truth, the generator output (no
filtering) and four transports. Rows: the 96x96 crop of frame 40 with the most ground-truth high-band energy, its high band
(sigma 1.5, x4) and the crop's centre row over all 50 frames (time downwards; straight streaks = stable texture, jitter = flicker).
Below each column: the high-band energy of the crop relative to the ground truth's, and its correlation with the ground-truth high
band. Sharper transports keep visibly more high band; the numbers show that what they keep is not more truthful.
  fig_qualitative_main  scene 192, the largest LPIPS gain of BFECC over bilinear (paper Fig. 5)
  fig_qualitative_more  scene 120, a typical scene (appendix)
Also writes results/indep/qualitative_crops.json with the printed numbers.
usage: make_qualitative.py VAL6_DIR FIG_DIR"""
import json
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
A, F, W = 0.8, 40, 96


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
    bg = band(crops[COLS[0][0]])
    highs, stats = {}, {}
    for k, c in crops.items():
        b = band(c)
        highs[k] = np.clip(0.5 + 4 * b / 255, 0, 1)
        stats[k] = {'energy': float((b ** 2).sum() / (bg ** 2).sum()),
                    'corr': float((b * bg).sum() / np.sqrt((b ** 2).sum() * (bg ** 2).sum()))}
    return crops, highs, slices, stats


def figure(v6, clip, out, title):
    rows, ratios = ['crop', 'high', 'xt'], [96, 96, 50]
    n = len(COLS); cell = (FULL - 0.02) / n
    h = cell * sum(ratios) / 96 + 0.33
    fig, axs = plt.subplots(3, n, figsize=(FULL, h), gridspec_kw={'height_ratios': ratios})
    label = {'crop': f'frame {F}', 'high': 'high band ×4', 'xt': 'x–t slice'}
    crops, highs, slices, stats = panels(v6, clip)
    for c, (name, _) in enumerate(COLS):
        axs[0, c].imshow(crops[name], interpolation='nearest')
        axs[1, c].imshow(highs[name], cmap='gray', vmin=0, vmax=1, interpolation='nearest')
        axs[2, c].imshow(slices[name], interpolation='nearest', aspect='auto')
        for ax in axs[:, c]:
            clean_image_axes(ax)
        axs[0, c].set_title(name, fontsize=7.5)
        if c:
            st = stats[name]
            axs[2, c].set_xlabel(f'energy {100 * st["energy"]:.0f}%  ·  corr {st["corr"]:.3f}', fontsize=6.5, labelpad=2)
        else:
            axs[2, c].set_xlabel('energy 100%  ·  corr 1', fontsize=6.5, labelpad=2, color='#888888')
    for r, row in enumerate(rows):
        badge(axs[r, 0], label[row], fs=6)
    fig.subplots_adjust(left=0.003, right=0.997, top=1 - 0.16 / h, bottom=0.16 / h, wspace=0.03, hspace=0.04)
    save(fig, out, title, dpi=250)
    return {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in stats.items()}


def main():
    v6, out = sys.argv[1], Path(sys.argv[2])
    res = {'192': figure(v6, '192', out, 'fig_qualitative_main'), '120': figure(v6, '120', out, 'fig_qualitative_more')}
    (R / 'results' / 'indep' / 'qualitative_crops.json').write_text(json.dumps(
        {'note': 'luma high band (sigma 1.5) of the 96x96 crop of frame 40: energy relative to the ground truth, correlation '
                 'with the ground-truth high band; val6 hard, our pipeline, a = 0.8', 'scenes': res}, indent=1))
    print(json.dumps(res))


if __name__ == '__main__':
    main()
