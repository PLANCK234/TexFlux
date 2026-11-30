"""Presentation media for the TexFlux website (CPU only, no model inference, original results untouched).

1. Transport studio: for the validation-6 clips used in the paper's qualitative figures (typical 120, best 192, worst 096;
   hard degradation, our pipeline's cached generator output `rdgcvt_hard`), run the paper's own recursion
   `texflux/eptp/eptp.propagate` at a = 0.8 with bilinear, limited BFECC and Lanczos-4, exactly as
   `texflux/tools/make_qualitative.py` does, and write every frame of GT / generator / transports as WebP.
2. Motivating-pipeline clips: split the cached 4-panel comparison videos (`texflux/videos/compare_*.mp4`) into their panels,
   dropping the burnt-in label bars (the site writes its own captions).

usage: python make_media.py VAL6_DIR OUT_DIR
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve()
REPO = HERE.parents[2]
TF = REPO / 'texflux'
sys.path.insert(0, str(TF / 'eptp')); sys.path.insert(0, str(REPO / 'generative_vsr')); sys.path.insert(0, str(REPO / 'vsr_reproduction'))
try:
    import skimage.metrics  # noqa: F401  (only needed by evaluation code that this script never calls)
except ImportError:
    import types
    _m = types.ModuleType('skimage.metrics')
    _m.peak_signal_noise_ratio = _m.structural_similarity = None
    sys.modules['skimage'] = types.ModuleType('skimage'); sys.modules['skimage.metrics'] = _m
import transports_more  # noqa: E402

transports_more.install()
from eptp import flow, propagate  # noqa: E402

A = 0.8
CLIPS = [('120', 'typical'), ('192', 'best'), ('096', 'worst')]
METHODS = [('bilinear', ('lin', 'plain')), ('bfecc', ('lin', 'bfecc')), ('lanczos', ('lz', 'plain'))]
Q = [cv2.IMWRITE_WEBP_QUALITY, 88]


def frames_of(d):
    return [cv2.imread(str(p), cv2.IMREAD_COLOR) for p in sorted(Path(d).glob('*.png'))]


def studio(v6, out):
    meta = []
    for clip, label in CLIPS:
        gt = frames_of(Path(v6) / 'gt' / clip); x = frames_of(Path(v6) / 'rdgcvt_hard' / clip)
        assert len(gt) == len(x) == 50, (clip, len(gt), len(x))
        flows = [None] + [(flow(x[t], x[t - 1]), flow(x[t - 1], x[t])) for t in range(1, len(x))]
        seqs = {'gt': gt, 'generator': x}
        for name, (interp, scheme) in METHODS:
            seqs[name] = [np.clip(np.rint(y), 0, 255).astype(np.uint8)
                          for y in propagate(x, A, interp, scheme, True, 1.0, flows=flows)]
        for name, s in seqs.items():
            d = out / 'studio' / clip / name
            d.mkdir(parents=True, exist_ok=True)
            for i, f in enumerate(s):
                cv2.imwrite(str(d / f'{i:02d}.webp'), f, Q)
        h, w = gt[0].shape[:2]
        meta.append({'clip': clip, 'label': label, 'frames': len(gt), 'width': w, 'height': h, 'a': A,
                     'generator': 'rdgcvt_hard (our pipeline, hard degradation)',
                     'layers': list(seqs.keys())})
        print('studio', clip, flush=True)
    return meta


def story(out):
    meta = []
    names = ['input', 'star_lora', 'rdgs', 'gt']
    for vid in ['compare_01_015_hard', 'compare_23_003_hard']:
        cap = cv2.VideoCapture(str(TF / 'videos' / f'{vid}.mp4'))
        i = 0
        while True:
            ok, im = cap.read()
            if not ok:
                break
            # 1280x752 frame: two rows of [40 px label bar + 336 px picture], two 640 px columns
            panels = [im[40:376, :640], im[40:376, 640:], im[416:752, :640], im[416:752, 640:]]
            for n, p in zip(names, panels):
                d = out / 'story' / vid / n
                d.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(d / f'{i:02d}.webp'), p, [cv2.IMWRITE_WEBP_QUALITY, 82])
            i += 1
        meta.append({'id': vid, 'frames': i, 'fps': 6, 'width': 640, 'height': 336, 'layers': names})
        print('story', vid, i, flush=True)
    return meta


def patch(v6, out, clip='120', frame=40, W=64):
    """Ground-truth luminance patch for the live transport demos: the W×W window of the frame with the highest
    sigma-1.5 high-band energy (same rule as make_qualitative.py), mirror-extended to 2W×2W so that it is periodic
    and continuous (the demos use periodic boundaries and an exact Fourier shift as the reference)."""
    img = cv2.imread(str(sorted((Path(v6) / 'gt' / clip).glob('*.png'))[frame]))
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hp = (g - cv2.GaussianBlur(g, (0, 0), 1.5)) ** 2
    e = cv2.boxFilter(hp, -1, (W, W), normalize=False)
    e[:W // 2 + 8], e[-W // 2 - 8:], e[:, :W // 2 + 8], e[:, -W // 2 - 8:] = 0, 0, 0, 0
    y, x = np.unravel_index(np.argmax(e), e.shape)
    p = g[y - W // 2:y + W // 2, x - W // 2:x + W // 2]
    p = np.vstack([np.hstack([p, p[:, ::-1]]), np.hstack([p[::-1], p[::-1, ::-1]])])
    cv2.imwrite(str(out / f'patch_{clip}.png'), np.clip(np.rint(p), 0, 255).astype(np.uint8))
    return {'clip': clip, 'frame': frame, 'window': [int(y - W // 2), int(x - W // 2), W], 'size': 2 * W, 'mirror': True}


def main():
    v6, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) > 3 and sys.argv[3] == '--patch-only':
        meta = json.loads((out / 'media.json').read_text())
        meta['patch'] = patch(v6, out)
        (out / 'media.json').write_text(json.dumps(meta, indent=1))
        print('patch ok', meta['patch'])
        return
    meta = {'studio': studio(v6, out), 'story': story(out), 'patch': patch(v6, out)}
    (out / 'media.json').write_text(json.dumps(meta, indent=1))
    print('ok')


if __name__ == '__main__':
    main()
