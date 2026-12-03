"""Overview figure (paper Fig. 2), drawn in TikZ (figures/src/fig_pipeline.tex). This script exports the three thumbnails it uses
(main-validation scene 192, mild degradation, official Real-ESRGAN, bilinear recursive filter at a = 0.4: the low-resolution input
upsampled by nearest neighbour, one generated frame, one filtered frame) and compiles the TikZ source to figures/fig_pipeline.pdf
and .png. The spectra in panel (b) are schematic, not measured.
usage: make_pipeline.py VAL6_DIR FIG_DIR"""
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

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

CLIP, GEN, A, W, F = '192', 'resrgan_mild', 0.4, 96, 40


def read_dir(d):
    return [cv2.imread(str(p)) for p in sorted(Path(d).glob('*.png'))]


def window(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    e = cv2.boxFilter((g - cv2.GaussianBlur(g, (0, 0), 1.5)) ** 2, -1, (W, W), normalize=False)
    e[:W // 2 + 8], e[-W // 2 - 8:], e[:, :W // 2 + 8], e[:, -W // 2 - 8:] = 0, 0, 0, 0
    y, x = np.unravel_index(np.argmax(e), e.shape)
    return y - W // 2, x - W // 2


def main():
    v6, figs = Path(sys.argv[1]), Path(sys.argv[2])
    src = figs / 'src'; src.mkdir(exist_ok=True)
    gt, x, lr = read_dir(v6 / 'gt' / CLIP), read_dir(v6 / GEN / CLIP), read_dir(v6 / 'lr_mild' / CLIP)
    flows = [None] + [(flow(x[t], x[t - 1]), flow(x[t - 1], x[t])) for t in range(1, len(x))]
    s = [np.clip(np.rint(y), 0, 255).astype(np.uint8) for y in propagate(x, A, 'lin', 'plain', True, 1.0, flows=flows)]
    y0, x0 = window(gt[F])
    sy, sx = gt[0].shape[0] / lr[0].shape[0], gt[0].shape[1] / lr[0].shape[1]
    up = lambda im: cv2.resize(im, (W * 3, W * 3), interpolation=cv2.INTER_NEAREST)  # noqa: E731  crisp thumbnails at 300 dpi
    cv2.imwrite(str(src / 'thumb_lr.png'), up(cv2.resize(lr[F][int(y0 / sy):int((y0 + W) / sy), int(x0 / sx):int((x0 + W) / sx)],
                                                         (W, W), interpolation=cv2.INTER_NEAREST)))
    cv2.imwrite(str(src / 'thumb_gen.png'), up(x[F][y0:y0 + W, x0:x0 + W]))
    cv2.imwrite(str(src / 'thumb_gen2.png'), up(x[F + 1][y0:y0 + W, x0:x0 + W]))
    cv2.imwrite(str(src / 'thumb_out.png'), up(s[F][y0:y0 + W, x0:x0 + W]))
    cv2.imwrite(str(src / 'thumb_gt.png'), up(gt[F][y0:y0 + W, x0:x0 + W]))
    subprocess.run(['pdflatex', '-interaction=nonstopmode', '-halt-on-error', 'fig_pipeline.tex'], cwd=src, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    shutil.copy(src / 'fig_pipeline.pdf', figs / 'fig_pipeline.pdf')
    subprocess.run(['pdftoppm', '-r', '250', '-png', '-singlefile', 'fig_pipeline.pdf', str((figs / 'fig_pipeline').resolve())], cwd=src,
                   check=True, stderr=subprocess.DEVNULL)
    print('ok')


if __name__ == '__main__':
    main()
