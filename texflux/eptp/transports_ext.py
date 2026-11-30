"""Extra transports for comparison with published alignment operators (eptp.py itself is hash-locked by validation 6).

ogwm   DGAF-VSR's Optical Guided Warping Module (Xu et al., CVPR 2026; examples/dgafvsr and pipeline_DGAFFeaAlign.py:925-930):
       nearest x4 upsampling -> bilinear flow warp at 4x -> nearest x1/4 downsampling. Transplanted as the transport T of
       our recursion, with CORRECT sampling coordinates.
         'ogwm'  torch nearest conventions (up: m -> floor(m/4); down: n -> 4n, the top-left sub-pixel of each block)
         'ogwmc' centred variant: down-samples at the block centre 4n+1.5, so that zero flow is exactly the identity
                 with symmetric rounding (the fairest version of the idea)
       Note: the released flow_warp normalises by (W-1) but calls grid_sample(align_corners=False), which samples at
       x*W/(W-1) - 0.5 (an extra -0.5 px at 4x resolution). Inside a trained network a constant offset can be absorbed;
       in a training-free recursion it would drift, so we do not transplant that offset.
       Uniform translation by r (fractional part), 1-D: the operator is a 2-tap interpolator with weight
       lambda(r) = clip(4 r - c', 0, 1) on the far neighbour (c' = 1.5 centred, 0 for torch down-sampling) instead of r
       (verified numerically against the operator): less dissipation (lambda(1-lambda) <= r(1-r)), but a position error
       lambda - r of up to 3/8 px (centred) or 3/4 px, always forward (torch conventions).
Usage: import transports_ext; transports_ext.install()  -> eptp.transport accepts scheme 'ogwm' / 'ogwmc'.
"""
import cv2
import numpy as np

import eptp

S = 4
_orig = eptp.transport


def ogwm(s, bw, centred=True, scale=S):
    h, w = s.shape[:2]
    u = np.repeat(np.repeat(s, scale, 0), scale, 1)
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    c = (scale - 1) / 2 if centred else 0.0
    mx = (scale * (gx + bw[..., 0]) + c).astype(np.float32)
    my = (scale * (gy + bw[..., 1]) + c).astype(np.float32)
    return cv2.remap(u, mx, my, cv2.INTER_LINEAR, borderMode=eptp.BORDER)


def lam(r, centred=True, scale=S):
    """effective far-neighbour weight of the 1-D operator for a shift with fractional part r (sampling at n - r)"""
    # sample position in up-coordinates: scale*(n - r) + c; neighbours x[n-1], x[n]
    c = (scale - 1) / 2 if centred else 0.0
    q = scale * (1 - r) + c  # position relative to block n-1 start
    m0 = np.floor(q); fr = q - m0
    # value = (1-fr) u[m0] + fr u[m0+1]; u[m] = x[n-1 + floor(m/scale)]
    i0, i1 = np.floor(m0 / scale), np.floor((m0 + 1) / scale)
    wn = (1 - fr) * (i0 >= 1) + fr * (i1 >= 1)  # weight on x[n] (block index 1) -> sampling n - r: weight on x[n-1] is the 'shift' weight
    return 1 - wn  # weight on x[n-1], i.e. the effective shift (bilinear: r)


def transport(s, bw, fw, interp='lin', scheme='plain', limiter=True):
    if scheme == 'ogwm':
        return ogwm(s, bw, centred=False)
    if scheme == 'ogwmc':
        return ogwm(s, bw, centred=True)
    return _orig(s, bw, fw, interp, scheme, limiter)


def install():
    eptp.transport = transport
