"""Flow-guided recursive temporal propagation with selectable transport, for studying numerical dissipation.

    s_0 = x_0
    s_t = Gamma_t[ (1 - m_t) x_t + m_t T_t(s_{t-1}) ],     m_t = a outside the forward-backward occlusion mask, 0 inside

T_t  transport of the previous state into frame t along the backward flow bw (frame t -> t-1), estimated on the inputs x:
     plain   one interpolation  W(s)                                   (bilinear = RDG-S / stabilize.py)
     bfecc   back-and-forth error compensation (Kim et al. 2005):  W( s + (s - W'(W(s))) / 2 ),  W' uses the forward flow
             fw (t-1 -> t); optional min-max limiter (Selle et al. 2008) clamps the result to the range of s around the
             departure point, which makes T non-expansive in the max norm.
Gamma_t  optional bounded energy correction of the high band (sigma 4):  y + (g - 1) * HP(y),
         g = clip(RMS_box(HP(x_t)) / RMS_box(HP(y)), 1, cap); cap = 1 switches it off.

Flow is DIS on the inputs and the occlusion test is the forward-backward check, both shared with vsr_reproduction/ and generative_vsr/.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'generative_vsr')); sys.path.insert(0, str(ROOT / 'vsr_reproduction'))
from analyze_edvr import occlusion_mask  # noqa: E402
from temporal_metrics import flow  # noqa: E402

INTERP = {'nearest': cv2.INTER_NEAREST, 'lin': cv2.INTER_LINEAR, 'cub': cv2.INTER_CUBIC, 'lz': cv2.INTER_LANCZOS4}
BORDER = cv2.BORDER_REFLECT  # synthetic periodic experiments set cv2.BORDER_WRAP


def remap(img, f, interp='lin'):
    """Note: cv2.remap quantises sub-pixel positions to 1/32 px (INTER_TAB_SIZE)."""
    h, w = f.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, gx + f[..., 0], gy + f[..., 1], INTERP[interp], borderMode=BORDER)


def transport(s, bw, fw, interp='lin', scheme='plain', limiter=True):
    """Move state s (frame t-1 coordinates) into frame t. bw: t -> t-1 flow, fw: t-1 -> t flow (only for bfecc)."""
    fwd = remap(s, bw, interp)
    if scheme == 'plain':
        return fwd
    if scheme != 'bfecc':
        raise ValueError(scheme)
    back = remap(fwd, fw, interp)
    out = remap(s + 0.5 * (s - back), bw, interp)
    if limiter:
        k = np.ones((3, 3), np.uint8)
        lo = remap(cv2.erode(s, k), bw, 'nearest')  # default morphology border: out-of-image pixels are ignored
        hi = remap(cv2.dilate(s, k), bw, 'nearest')
        out = np.minimum(np.maximum(out, lo), hi)
    return out


def highpass(img, sigma=4.0):
    return img - cv2.GaussianBlur(img, (0, 0), sigma)


def energy_correct(y, x, cap, box=15, sigma=4.0):
    if cap <= 1:
        return y
    hy, hx = highpass(y, sigma), highpass(x, sigma)

    def rms(h):
        return np.sqrt(cv2.blur((h ** 2).mean(-1), (box, box)) + 1e-3)
    g = np.clip(rms(hx) / rms(hy), 1, cap)[..., None]
    return y + (g - 1) * hy


def propagate(frames, a, interp='lin', scheme='plain', limiter=True, cap=1.0, box=15, flows=None):
    """Generator of float32 frames. frames: list of uint8/float BGR images. flows: optional list of (bw, fw) per t>=1."""
    prev = None
    for t, x in enumerate(frames):
        xf = x.astype(np.float32)
        y = xf
        if prev is not None and a > 0:
            if flows is None:
                bw, fw = flow(x, frames[t - 1]), flow(frames[t - 1], x)
            else:
                bw, fw = flows[t]
            m = (~occlusion_mask(bw, fw)).astype(np.float32)[..., None] * a
            y = (1 - m) * xf + m * transport(prev, bw, fw, interp, scheme, limiter)
            y = energy_correct(y, xf, cap, box)
        prev = y
        yield y


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--in-root', type=Path, required=True)
    p.add_argument('--clips', nargs='+', required=True)
    p.add_argument('--out-root', type=Path, required=True)
    p.add_argument('--a', type=float, required=True)
    p.add_argument('--interp', choices=['lin', 'cub', 'lz'], default='lin')
    p.add_argument('--scheme', choices=['plain', 'bfecc'], default='plain')
    p.add_argument('--no-limiter', action='store_true')
    p.add_argument('--cap', type=float, default=1.0, help='energy-correction gain cap; 1 = off')
    p.add_argument('--box', type=int, default=15)
    args = p.parse_args()
    from make_degraded_lr import files_of
    for clip in args.clips:
        out = args.out_root / clip
        out.mkdir(parents=True, exist_ok=False)
        frames = [cv2.imread(str(f), cv2.IMREAD_COLOR) for f in files_of(args.in_root / clip)]
        for i, y in enumerate(propagate(frames, args.a, args.interp, args.scheme, not args.no_limiter, args.cap, args.box), 1):
            cv2.imwrite(str(out / f'{i:06d}.png'), np.clip(np.rint(y), 0, 255).astype(np.uint8))
        print(clip, i, 'frames', flush=True)


if __name__ == '__main__':
    main()
