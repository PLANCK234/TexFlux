"""Transport demonstration (paper Fig. 3): a real ground-truth texture patch (main-validation scene 120, the website's
patch_120.png) is moved by (0.30, 0.15) px per step by pure transport (no generator, no averaging), on a
periodic grid (32 steps). Columns: exact Fourier shift, bilinear, OpenCV cubic (Keys A = -0.75), OpenCV Lanczos-4, limited BFECC.
Rows: the patch and its high band (sigma 1.5, x4). Printed per column: high-band energy relative to the exact shift and the
residual drift against the exact shift (peak of the cross-correlation of low-passed luma, parabolic sub-pixel fit).
usage: make_transport_demo.py PATCH_PNG FIG_DIR"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / 'tools'))
from paperstyle import COL, badge, clean_image_axes, plt, save  # noqa: E402,F401
sys.path.insert(0, str(R / 'eptp'))
try:  # eptp imports shared pipeline modules, one of which imports skimage metrics that this figure does not use
    import skimage.metrics  # noqa: F401
except ImportError:
    import types
    _m = types.ModuleType('skimage.metrics')
    _m.peak_signal_noise_ratio = _m.structural_similarity = None
    sys.modules['skimage'] = types.ModuleType('skimage'); sys.modules['skimage.metrics'] = _m
import eptp  # noqa: E402

V, T, C = (0.30, 0.15), 32, 64  # velocity (px/step), steps, displayed centre crop
eptp.BORDER = cv2.BORDER_WRAP  # periodic grid, as in the synthetic experiments


def luma(img):
    return 0.114 * img[..., 0] + 0.587 * img[..., 1] + 0.299 * img[..., 2]


def exact_shift(img, dx, dy):
    h, w = img.shape[:2]
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None]
    ph = np.exp(-2j * np.pi * (fx * dx + fy * dy))
    return np.stack([np.real(np.fft.ifft2(np.fft.fft2(img[..., c]) * ph)) for c in range(img.shape[2])], -1)


def drift(ref, img, n):
    a = cv2.GaussianBlur(luma(ref), (0, 0), 2)[n:2 * n, n:2 * n]; b = cv2.GaussianBlur(luma(img), (0, 0), 2)[n:2 * n, n:2 * n]
    a, b = a - a.mean(), b - b.mean()
    x = np.fft.fftshift(np.real(np.fft.ifft2(np.fft.fft2(b) * np.conj(np.fft.fft2(a)))))
    y0, x0 = np.unravel_index(np.argmax(x), x.shape)

    def sub(c, m, p):
        d = m - 2 * c + p
        return 0.0 if d == 0 else 0.5 * (m - p) / d
    dy = y0 - n // 2 + sub(x[y0, x0], x[y0 - 1, x0], x[y0 + 1, x0]); dx = x0 - n // 2 + sub(x[y0, x0], x[y0, x0 - 1], x[y0, x0 + 1])
    return float(np.hypot(dx, dy))


def run(p, interp, scheme):
    h, w = p.shape[:2]
    bw = np.zeros((h, w, 2), np.float32); bw[..., 0], bw[..., 1] = -V[0], -V[1]
    fw = -bw
    s = p.copy()
    for _ in range(T):
        s = eptp.transport(s, bw, fw, interp, scheme, limiter=(scheme == 'bfecc'))
    return s


def main():
    patch, out = cv2.imread(sys.argv[1]).astype(np.float32), Path(sys.argv[2])
    p = np.tile(patch, (3, 3, 1))  # periodic canvas; the limiter's morphology then never sees an edge near the centre
    ref = exact_shift(p, V[0] * T, V[1] * T)
    cols = [('exact shift', ref), ('bilinear', run(p, 'lin', 'plain')), ('OpenCV cubic', run(p, 'cub', 'plain')),
            ('Lanczos-4', run(p, 'lz', 'plain')), ('limited BFECC', run(p, 'lin', 'bfecc'))]
    n = patch.shape[0]; o = n + (n - C) // 2
    crop = lambda a: a[o:o + C, o:o + C]  # noqa: E731

    def hp(a):
        g = luma(a)
        return g - cv2.GaussianBlur(g, (0, 0), 1.5)
    e_ref = float((crop(hp(ref)) ** 2).sum())
    stats = {}
    for name, img in cols:
        stats[name] = {'energy': round(float((crop(hp(img)) ** 2).sum()) / e_ref, 3), 'drift_px': round(drift(ref, img, n), 3)}
    shown = [cols[i] for i in (0, 1, 2, 4)]  # exact, bilinear, OpenCV cubic, limited BFECC; Lanczos-4 is reported in the caption
    # reference crosshair through the strongest vertical and horizontal edges of the exact shift: displacement shows against it
    hr = crop(hp(ref)); gx = np.abs(np.diff(hr, axis=1)).sum(0); gy = np.abs(np.diff(hr, axis=0)).sum(1)
    xc, yc = int(np.argmax(gx[8:-8])) + 8.5, int(np.argmax(gy[8:-8])) + 8.5
    cell = (COL - 0.02) / len(shown)
    h = 2 * cell + 0.32
    fig, axs = plt.subplots(2, len(shown), figsize=(COL, h))
    for c, (name, img) in enumerate(shown):
        axs[0, c].imshow(np.clip(crop(img)[..., ::-1] / 255, 0, 1), interpolation='nearest')
        axs[1, c].imshow(np.clip(0.5 + 4 * crop(hp(img)) / 255, 0, 1), cmap='gray', vmin=0, vmax=1, interpolation='nearest')
        axs[0, c].set_title(name, fontsize=7.5)
        st = stats[name]
        axs[1, c].set_xlabel(f'{100 * st["energy"]:.0f}% · {st["drift_px"]:.1f} px', fontsize=6.5, labelpad=2)
        for ax in axs[:, c]:
            clean_image_axes(ax)
            ax.axvline(xc, color='#00B4D8', lw=0.6, ls=(0, (2, 1.5))); ax.axhline(yc, color='#00B4D8', lw=0.6, ls=(0, (2, 1.5)))
    badge(axs[0, 0], 'patch', fs=6); badge(axs[1, 0], 'high band ×4', fs=6)
    fig.subplots_adjust(left=0.003, right=0.997, top=1 - 0.15 / h, bottom=0.14 / h, wspace=0.03, hspace=0.04)
    save(fig, out, 'fig_transport', dpi=300)
    (R / 'results' / 'theory' / 'transport_demo.json').write_text(json.dumps({'velocity': V, 'steps': T, 'crop': C, 'columns': stats}, indent=1))
    print(json.dumps(stats))


if __name__ == '__main__':
    main()
