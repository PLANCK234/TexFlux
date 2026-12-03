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


def hero(v6, out, clip='120', gen='resrgan_mild', a=0.4, R=120):
    """Hero player (paper Fig. 1, animated): main-validation scene 120, mild degradation, official Real-ESRGAN; ground truth,
    the per-frame generator, and the generator after the bilinear recursive filter at a = 0.4. An R x R crop centred on the
    96 x 96 window of frame 40 with the most ground-truth high-band energy (the teaser's window). Per layer, over the crop:
    the warp error along DIS flow computed on the ground truth (grey levels, luma, forward-backward-consistent pixels) and
    the correlation of the luma high band (sigma 1.5) with the ground truth's, both averaged over frames."""
    gt = frames_of(Path(v6) / 'gt' / clip); x = frames_of(Path(v6) / gen / clip)
    flows = [None] + [(flow(x[t], x[t - 1]), flow(x[t - 1], x[t])) for t in range(1, len(x))]
    filt = [np.clip(np.rint(y), 0, 255).astype(np.uint8) for y in propagate(x, a, 'lin', 'plain', True, 1.0, flows=flows)]
    g40 = cv2.cvtColor(gt[40], cv2.COLOR_BGR2GRAY).astype(np.float32)
    e = cv2.boxFilter((g40 - cv2.GaussianBlur(g40, (0, 0), 1.5)) ** 2, -1, (96, 96), normalize=False)
    e[:56], e[-56:], e[:, :56], e[:, -56:] = 0, 0, 0, 0
    cy, cx = np.unravel_index(np.argmax(e), e.shape)
    H, Wd = g40.shape
    y0, x0 = int(np.clip(cy - R // 2, 0, H - R)), int(np.clip(cx - R // 2, 0, Wd - R))
    seqs = {'gt': gt, 'generator': x, 'filtered': filt}
    luma = lambda f: cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)  # noqa: E731
    band = lambda f: luma(f) - cv2.GaussianBlur(luma(f), (0, 0), 1.5)  # noqa: E731
    gy, gx = np.mgrid[0:H, 0:Wd].astype(np.float32)
    stats = {k: {'warp': [], 'corr': []} for k in seqs}
    for t in range(len(gt)):
        bg = band(gt[t])[y0:y0 + R, x0:x0 + R]
        if t:
            fb = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
            u8p, u8c = luma(gt[t - 1]).astype(np.uint8), luma(gt[t]).astype(np.uint8)
            bw = fb.calc(u8c, u8p, None); fw = fb.calc(u8p, u8c, None)
            back = cv2.remap(fw, gx + bw[..., 0], gy + bw[..., 1], cv2.INTER_LINEAR)
            ok = (np.linalg.norm(bw + back, axis=-1) < 0.5)[y0:y0 + R, x0:x0 + R]
        for k, s in seqs.items():
            b = band(s[t])[y0:y0 + R, x0:x0 + R]
            stats[k]['corr'].append(float((b * bg).sum() / np.sqrt((b * b).sum() * (bg * bg).sum() + 1e-9)))
            if t:
                prev = cv2.remap(luma(s[t - 1]), gx + bw[..., 0], gy + bw[..., 1], cv2.INTER_LINEAR)
                d = np.abs(luma(s[t]) - prev)[y0:y0 + R, x0:x0 + R]
                stats[k]['warp'].append(float(d[ok].mean()))
    for k, s in seqs.items():
        d = out / 'hero' / k
        d.mkdir(parents=True, exist_ok=True)
        for i, f in enumerate(s):
            cv2.imwrite(str(d / f'{i:02d}.webp'), f[y0:y0 + R, x0:x0 + R], [cv2.IMWRITE_WEBP_QUALITY, 90])
    res = {k: {'warp_error': round(float(np.mean(v['warp'])), 2), 'corr_hf': round(float(np.mean(v['corr'])), 3)} for k, v in stats.items()}
    print('hero', res, flush=True)
    return {'clip': clip, 'generator': f'{gen} (official Real-ESRGAN, mild degradation)', 'a': a, 'frames': len(gt), 'size': R,
            'window': [y0, x0, R], 'layers': list(seqs.keys()), 'stats': res,
            'note': 'warp_error: mean |frame - previous frame warped along DIS flow on the ground truth|, grey levels, luma; '
                    'corr_hf: correlation of the luma high band (sigma 1.5) with the ground truth, mean over frames; crop only'}


def main():
    v6, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) > 3 and sys.argv[3] == '--hero-only':
        meta = json.loads((out / 'media.json').read_text())
        meta['hero'] = hero(v6, out)
        (out / 'media.json').write_text(json.dumps(meta, indent=1))
        return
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
