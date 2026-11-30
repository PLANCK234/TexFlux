"""Frequency-aware fusion of a faithful video (EDVR) and a generative video (STAR), with temporal detail filtering.

    r_t   = HP_sigma(detail_t) - HP_sigma(structure_t)            high-frequency residual the generator adds
    d_t   = (1 - a*m_t) * r_t + a*m_t * warp(d_{t-1})             flow-guided recursive averaging (temporal = a)
    out_t = structure_t + gain * d_t

Low frequencies always come from ``structure``. ``warp`` uses DIS optical flow estimated on the structure video (no ground
truth), ``m_t`` is 1 where the flow passes the forward-backward check. gain=0 returns the structure video, sigma->inf with
gain=1, a=0 returns the detail video.

``backprojection``: data consistency, out <- out + up(LR - down(out)), where down is the known MATLAB-bicubic x1/4: the band the
low-resolution frame observes is taken from the measurement, the generator only fills the rest. Assumes that degradation.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'vsr_reproduction'))
from analyze_edvr import occlusion_mask, warp  # noqa: E402
from temporal_metrics import flow  # noqa: E402
from metrics import matlab_resize_matrix  # noqa: E402


def highpass(img, sigma):
    img = img.astype(np.float32)
    return img if sigma <= 0 else img - cv2.GaussianBlur(img, (0, 0), sigma)


def fused(structure, detail, sigma, gain=1.0, temporal=0.0):
    """Generator of fused uint8 BGR frames from two equally long frame lists."""
    if len(structure) != len(detail):
        raise ValueError(f'{len(structure)} vs {len(detail)} frames')
    prev_d = None
    for t, (s, d) in enumerate(zip(structure, detail)):
        r = highpass(d, sigma) - highpass(s, sigma)
        if temporal > 0 and prev_d is not None:
            bw, fw = flow(s, structure[t - 1]), flow(structure[t - 1], s)  # t -> t-1 and t-1 -> t
            m = (~occlusion_mask(bw, fw)).astype(np.float32)[..., None] * temporal
            r = (1 - m) * r + m * warp(prev_d, bw)
        prev_d = r.astype(np.float32)
        yield np.clip(np.rint(s.astype(np.float32) + gain * r), 0, 255).astype(np.uint8)


_MATS = {}


def down4(img):
    """Antialiased bicubic x1/4 on a float image (no rounding between passes)."""
    h, w = img.shape[:2]
    for n in (h, w):
        if n not in _MATS:
            _MATS[n] = matlab_resize_matrix(n, n // 4, 0.25).astype(np.float32)
    x = np.tensordot(_MATS[h], img, axes=(1, 0))
    return np.tensordot(x, _MATS[w], axes=(1, 1)).transpose(0, 2, 1)


def backproject(img, lr, iterations):
    x = img.astype(np.float32)
    for _ in range(int(iterations)):
        x = x + cv2.resize(lr.astype(np.float32) - down4(x), (x.shape[1], x.shape[0]), interpolation=cv2.INTER_CUBIC)
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)
