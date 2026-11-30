"""Further baseline transports (added 2026-11-30 for the review; eptp.py and transports_ext.py stay hash-locked).

maccormack  limited MacCormack (Selle et al. 2008): fwd = W s, back = W' fwd, out = fwd + (s - back)/2, then the same min-max
            limiter as BFECC. Two remaps instead of three; the error estimate is added at the arrival pixel without being
            advected, which is exact only for vanishing displacement.
plainlim    plain interpolation (any kernel) followed by the min-max limiter ("limited Lanczos"/"limited cubic").
bfeccA      BFECC with a per-pixel correction strength beta = exp(-e_fb^2 / (2 sigma_f^2)), e_fb the forward-backward flow
            error (the quantity of the occlusion test); beta = 0 is plain, beta = 1 is BFECC. Exploratory.
Usage: import transports_more; transports_more.install()   (also installs transports_ext: ogwm, ogwmc)
"""
import cv2
import numpy as np

import eptp
import transports_ext

SIGMA_F = 0.5


def _morph(s, op):
    """3x3 erode/dilate whose boundary handling matches eptp.BORDER. cv2's default morphology border ignores outside pixels,
    which is consistent with BORDER_REFLECT (outside pixels are copies of inside ones) but NOT with BORDER_WRAP: on periodic
    synthetic data the window at the image edge then misses the wrapped-around neighbours and the limiter clips wrongly
    (found 2026-11-30; affects the limited schemes in the periodic experiments E3/E6, not the real-video experiments)."""
    k = np.ones((3, 3), np.uint8)
    if eptp.BORDER == cv2.BORDER_WRAP:
        p = cv2.copyMakeBorder(s, 1, 1, 1, 1, cv2.BORDER_WRAP)
        return op(p, k)[1:-1, 1:-1]
    return op(s, k)


def limiter(out, s, bw):
    lo = eptp.remap(_morph(s, cv2.erode), bw, 'nearest'); hi = eptp.remap(_morph(s, cv2.dilate), bw, 'nearest')
    return np.minimum(np.maximum(out, lo), hi)


def fb_error(bw, fw):
    back = eptp.remap(fw, bw, 'lin')  # fw sampled at the departure point
    return np.sqrt(((bw + back) ** 2).sum(-1))


def transport(s, bw, fw, interp='lin', scheme='plain', limiter_on=True):
    if scheme == 'maccormack':
        fwd = eptp.remap(s, bw, interp); back = eptp.remap(fwd, fw, interp)
        out = fwd + 0.5 * (s - back)
        return limiter(out, s, bw) if limiter_on else out
    if scheme == 'plainlim':
        return limiter(eptp.remap(s, bw, interp), s, bw)
    if scheme == 'bfecc' and limiter_on:  # same as eptp.transport, with the boundary-consistent limiter
        fwd = eptp.remap(s, bw, interp); back = eptp.remap(fwd, fw, interp)
        return limiter(eptp.remap(s + 0.5 * (s - back), bw, interp), s, bw)
    if scheme == 'bfeccA':
        fwd = eptp.remap(s, bw, interp); back = eptp.remap(fwd, fw, interp)
        beta = np.exp(-fb_error(bw, fw) ** 2 / (2 * SIGMA_F ** 2)).astype(np.float32)  # at the arrival pixel, like bw
        if s.ndim == 3:
            beta = beta[..., None]
        out = fwd + 0.5 * eptp.remap(s - back, bw, interp) * beta
        return limiter(out, s, bw) if limiter_on else out
    return transports_ext.transport(s, bw, fw, interp, scheme, limiter_on)


def install():
    eptp.transport = transport
