"""Full-reference metrics under two explicitly named protocols.

* ``part1``: the baselines protocol - RGB, ``crop`` HR pixels removed per edge,
  PSNR and SSIM identical to ``skimage.metrics`` defaults (7x7 uniform window,
  sample covariance, channel average), as used in ``baselines/run.py``.
* ``basicsr``: the protocol of the EDVR paper / BasicSR test scripts -
  ``calculate_psnr`` / ``calculate_ssim`` with an 11x11 Gaussian window
  (sigma 1.5), optional Y channel (ITU-R BT.601, MATLAB ``rgb2ycbcr``),
  ``crop_border`` usually 0. REDS4 is reported on RGB, Vimeo90K-T on Y.

The GPU (float64) implementations below are checked against CPU references
(``skimage`` and a line-by-line port of BasicSR) by ``python metrics.py``.
"""
import math

import cv2
import numpy as np
import torch
import torch.nn.functional as F

# ---------------------------------------------------------------- CPU references


def bgr_to_y(img):
    """uint8/float BGR (0..255) -> float64 Y in [16, 235], like BasicSR to_y_channel."""
    img = img.astype(np.float32) / 255.0
    y = ((np.dot(img, [24.966, 128.553, 65.481]) + 16.0) / 255.0).astype(np.float32) * 255.0
    return y.astype(np.float64)[..., None]


def basicsr_psnr(img, img2, crop_border=0, test_y_channel=False):
    if crop_border:
        img, img2 = img[crop_border:-crop_border, crop_border:-crop_border], img2[crop_border:-crop_border, crop_border:-crop_border]
    if test_y_channel:
        img, img2 = bgr_to_y(img), bgr_to_y(img2)
    mse = np.mean((img.astype(np.float64) - img2.astype(np.float64)) ** 2)
    return float('inf') if mse == 0 else 10.0 * np.log10(255.0 * 255.0 / mse)


def _basicsr_ssim_single(img, img2):
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())
    mu1 = cv2.filter2D(img, -1, window)[5:-5, 5:-5]
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mu1_sq, mu2_sq, mu1_mu2 = mu1 ** 2, mu2 ** 2, mu1 * mu2
    sigma1_sq = cv2.filter2D(img ** 2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2 ** 2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img * img2, -1, window)[5:-5, 5:-5] - mu1_mu2
    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))
    return ssim_map.mean()


def basicsr_ssim(img, img2, crop_border=0, test_y_channel=False):
    if crop_border:
        img, img2 = img[crop_border:-crop_border, crop_border:-crop_border], img2[crop_border:-crop_border, crop_border:-crop_border]
    if test_y_channel:
        img, img2 = bgr_to_y(img), bgr_to_y(img2)
    img, img2 = img.astype(np.float64), img2.astype(np.float64)
    return float(np.mean([_basicsr_ssim_single(img[..., i], img2[..., i]) for i in range(img.shape[2])]))


# ---------------------------------------------------------------- GPU versions


class GPUMetrics:
    """Batched-free float64 GPU implementation of both protocols for uint8 BGR frames."""

    def __init__(self, device):
        self.device = torch.device(device)
        g = torch.from_numpy(cv2.getGaussianKernel(11, 1.5)[:, 0]).to(self.device, torch.float64)
        # outer(g, g) is separable: two 1-D passes give the same valid 11x11 filter.
        self.gauss_v, self.gauss_h = g.view(1, 1, 11, 1), g.view(1, 1, 1, 11)

    def tensor(self, img_bgr):
        """uint8 HxWx3 BGR (numpy or torch, any device) -> (3, H, W) float64 on self.device."""
        if not torch.is_tensor(img_bgr):
            img_bgr = torch.from_numpy(np.ascontiguousarray(img_bgr))
        return img_bgr.to(self.device).permute(2, 0, 1).to(torch.float64)

    def all_protocols(self, sr_bgr, gt_bgr, crop=4):
        """Baselines protocol (cropped RGB), BasicSR RGB and BasicSR Y (both crop 0) from one conversion."""
        a, b = self.tensor(sr_bgr), self.tensor(gt_bgr)
        ac, bc = self._crop(a, crop), self._crop(b, crop)
        ya, yb = self._y(a), self._y(b)
        return {'part1': (self.psnr(ac, bc), self.ssim_skimage(ac, bc)),
                'basicsr_rgb': (self.psnr(a, b), self.ssim_gauss(a, b)),
                'basicsr_y': (self.psnr(ya, yb), self.ssim_gauss(ya, yb))}

    @staticmethod
    def _crop(x, c):
        return x[..., c:-c, c:-c] if c else x

    @staticmethod
    def _y(x):
        # x: (3, H, W) float64 BGR 0..255 -> (1, H, W) Y in [16, 235]
        w = torch.tensor([24.966, 128.553, 65.481], dtype=x.dtype, device=x.device) / 255.0
        return (torch.einsum('chw,c->hw', x, w) + 16.0)[None]

    @staticmethod
    def psnr(a, b):
        mse = torch.mean((a - b) ** 2).item()
        return float('inf') if mse == 0 else 10.0 * math.log10(255.0 * 255.0 / mse)

    @staticmethod
    def _ssim_from_filter(a, b, filt, cov_norm):
        c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
        x, y = a[:, None], b[:, None]  # (C, 1, H, W): channels are filtered independently
        ux, uy = filt(x), filt(y)
        uxx, uyy, uxy = filt(x * x), filt(y * y), filt(x * y)
        vx, vy, vxy = cov_norm * (uxx - ux * ux), cov_norm * (uyy - uy * uy), cov_norm * (uxy - ux * uy)
        s = ((2 * ux * uy + c1) * (2 * vxy + c2)) / ((ux * ux + uy * uy + c1) * (vx + vy + c2))
        return s.mean(dim=(1, 2, 3)).mean().item()  # mean per channel, then over channels

    def ssim_skimage(self, a, b):
        # skimage defaults: 7x7 uniform window, sample covariance, mean over the
        # region at least 3 px from the border (== valid convolution).
        return self._ssim_from_filter(a, b, lambda t: F.avg_pool2d(t, 7, stride=1), 49.0 / 48.0)

    def ssim_gauss(self, a, b):
        return self._ssim_from_filter(a, b, lambda t: F.conv2d(F.conv2d(t, self.gauss_v), self.gauss_h), 1.0)

    def part1(self, sr_bgr, gt_bgr, crop=4):
        a, b = self._crop(self.tensor(sr_bgr), crop), self._crop(self.tensor(gt_bgr), crop)
        return self.psnr(a, b), self.ssim_skimage(a, b)

    def basicsr(self, sr_bgr, gt_bgr, crop=0, y=False):
        a, b = self._crop(self.tensor(sr_bgr), crop), self._crop(self.tensor(gt_bgr), crop)
        if y:
            a, b = self._y(a), self._y(b)
        return self.psnr(a, b), self.ssim_gauss(a, b)


def null_inf(value):
    return None if value is None or not math.isfinite(value) else float(value)


# ---------------------------------------------------------------- MATLAB bicubic


def _cubic(x):
    ax = np.abs(x)
    return ((1.5 * ax ** 3 - 2.5 * ax ** 2 + 1) * (ax <= 1)
            + (-0.5 * ax ** 3 + 2.5 * ax ** 2 - 4 * ax + 2) * ((ax > 1) & (ax <= 2)))


def matlab_resize_matrix(in_len, out_len, scale):
    """Dense matrix of MATLAB imresize(..., 'bicubic') with antialiasing along one axis."""
    kernel_width = 4.0 / scale if scale < 1 else 4.0
    u = np.arange(1, out_len + 1, dtype=np.float64) / scale + 0.5 * (1 - 1 / scale)
    left = np.floor(u - kernel_width / 2)
    p = int(math.ceil(kernel_width)) + 2
    ind = left[:, None] + np.arange(p)[None]
    dist = u[:, None] - ind
    w = scale * _cubic(dist * scale) if scale < 1 else _cubic(dist)
    w /= w.sum(1, keepdims=True)
    aux = np.concatenate([np.arange(in_len), np.arange(in_len)[::-1]])  # symmetric boundary
    ind = aux[np.mod(ind - 1, 2 * in_len).astype(int)]
    matrix = np.zeros((out_len, in_len))
    for i in range(out_len):
        np.add.at(matrix[i], ind[i], w[i])
    return matrix


def matlab_imresize(img, scale, uint8_between_passes=True):
    """MATLAB-compatible bicubic imresize of a uint8 HxWxC image (rows first)."""
    h, w = img.shape[:2]
    oh, ow = int(math.ceil(h * scale)), int(math.ceil(w * scale))
    mh, mw = matlab_resize_matrix(h, oh, scale), matlab_resize_matrix(w, ow, scale)
    c = img.shape[2]
    out = (mh @ img.astype(np.float64).reshape(h, w * c)).reshape(oh, w, c)  # rows (BLAS matmul)
    if uint8_between_passes:  # imresizemex returns the input class after each pass
        out = np.clip(np.round(out), 0, 255)
    out = (mw @ out.transpose(1, 0, 2).reshape(w, oh * c)).reshape(ow, oh, c).transpose(1, 0, 2)  # columns
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- self-test


def _self_test():
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity
    rng = np.random.default_rng(0)
    gt = cv2.GaussianBlur(rng.integers(0, 256, (96, 128, 3), dtype=np.uint8), (0, 0), 2)
    sr = np.clip(gt.astype(int) + rng.integers(-12, 13, gt.shape), 0, 255).astype(np.uint8)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    m = GPUMetrics(device)
    for crop in (0, 4):
        a, b = (sr[crop:-crop, crop:-crop], gt[crop:-crop, crop:-crop]) if crop else (sr, gt)
        ref = (peak_signal_noise_ratio(b, a, data_range=255), structural_similarity(b, a, channel_axis=2, data_range=255))
        got = m.part1(sr, gt, crop)
        print(f'part1 crop={crop}: skimage {ref} gpu {got}')
        assert abs(ref[0] - got[0]) < 1e-9 and abs(ref[1] - got[1]) < 1e-9
        for y in (False, True):
            ref = (basicsr_psnr(sr, gt, crop, y), basicsr_ssim(sr, gt, crop, y))
            got = m.basicsr(sr, gt, crop, y)
            print(f'basicsr crop={crop} y={y}: cpu {ref} gpu {got}')
            assert abs(ref[0] - got[0]) < 1e-4 and abs(ref[1] - got[1]) < 1e-6
        both = m.all_protocols(torch.from_numpy(sr).to(device), torch.from_numpy(gt).to(device), crop)
        assert both['part1'] == m.part1(sr, gt, crop)
        assert both['basicsr_rgb'] == m.basicsr(sr, gt, 0, False) and both['basicsr_y'] == m.basicsr(sr, gt, 0, True)
    print('metric self-test passed on', device)


if __name__ == '__main__':
    _self_test()
