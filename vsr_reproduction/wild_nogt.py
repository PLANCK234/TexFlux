"""Run every method on real low-resolution inputs that have no ground truth.

Used for protocol B of the wild videos (native-resolution crops, see
prepare_wild.py). Without a reference, only no-reference measures are possible:

* ``warp_error``: temporal stability. Motion is estimated once from the *input*
  (OpenCV DIS flow between LR frames t and t-1, forward-backward checked),
  upsampled x4, and used to warp each method's output frame t-1 onto frame t;
  the mean absolute difference (0..255) over consistent pixels is reported. All
  methods are judged against the same motion. Blurrier outputs score lower, so
  read it together with sharpness.
* ``sharpness``: mean Sobel gradient magnitude of the output's luma (0..255
  scale). Higher means more high-frequency content, which can be real detail,
  ringing or amplified noise; visual inspection decides which.

Outputs: preview.mp4 per method, lossless PNG for --png-frames, and a JSON summary.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from analyze_edvr import occlusion_mask, warp
from benchmark import mean, read_dir
from methods import DESCRIPTIONS, METHODS, MethodBank
from temporal_metrics import flow


def sharpness(img_bgr):
    y = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx, gy = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.sqrt(gx * gx + gy * gy).mean())


def input_motion(lr):
    """Per pair (t-1, t): backward flow t->t-1 in HR pixels and a validity mask on the HR grid."""
    out = [None]
    for t in range(1, len(lr)):
        f_bw, f_fw = flow(lr[t], lr[t - 1]), flow(lr[t - 1], lr[t])
        valid = ~occlusion_mask(f_bw, f_fw)
        out.append((f_bw, valid))
    return out


def upscale(f_bw, valid, shape):
    h, w = shape[:2]
    f = cv2.resize(f_bw, (w, h), interpolation=cv2.INTER_LINEAR) * 4.0
    v = cv2.resize(valid.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    return f, v


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lr-root', required=True)
    p.add_argument('--clips', nargs='+', required=True)
    p.add_argument('--methods', nargs='+', choices=METHODS, default=['bicubic', 'lanczos', 'temporal', 'edsr',
                                                                       'edvr_vimeo', 'edvr_reds'])
    p.add_argument('--edsr-checkpoint')
    p.add_argument('--edvr-reds-checkpoint')
    p.add_argument('--edvr-vimeo-checkpoint')
    p.add_argument('--tecogan-weights', help='TecoGAN weights .npz (tecogan_verify_tf.py --export)')
    p.add_argument('--device', default='cuda')
    p.add_argument('--crop', type=int, default=4, help='HR border pixels ignored by the measures')
    p.add_argument('--save-dir', type=Path, required=True)
    p.add_argument('--png-frames', nargs='*', type=int, default=[], help='1-based frames saved as PNG')
    p.add_argument('--fps', type=float, default=30)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error(f'{args.out} exists')
    bank = MethodBank(args.methods, args.device, args.edsr_checkpoint, args.edvr_reds_checkpoint,
                      args.edvr_vimeo_checkpoint, args.tecogan_weights)
    c = args.crop
    crop = (lambda a: a[c:-c, c:-c]) if c else (lambda a: a)
    results = {m: {'description': DESCRIPTIONS[m], 'per_clip': {}, 'per_frame': {}} for m in args.methods}
    started = time.time()
    for clip in args.clips:
        lr = read_dir(Path(args.lr_root) / clip)
        motion = input_motion(lr)
        input_folder = args.save_dir / clip / 'input_lr'
        input_folder.mkdir(parents=True, exist_ok=True)
        for k in args.png_frames:
            if 1 <= k <= len(lr):
                cv2.imwrite(str(input_folder / f'{k:06d}.png'), lr[k - 1])
        for method in args.methods:
            folder = args.save_dir / clip / method
            folder.mkdir(parents=True, exist_ok=False)
            writer, prev, seconds = None, None, 0.0
            rows = {'sharpness': [], 'warp_error': []}
            generator = bank.sequence(method, lr)
            for i in range(len(lr)):
                t0 = time.perf_counter()
                sr = next(generator)
                seconds += time.perf_counter() - t0
                rows['sharpness'].append(sharpness(crop(sr)))
                if prev is not None:
                    f_bw, valid = upscale(*motion[i], sr.shape)
                    err = np.abs(sr.astype(np.float32) - warp(prev, f_bw).astype(np.float32)).mean(-1)
                    rows['warp_error'].append(float(crop(err)[crop(valid)].mean()))
                prev = sr
                if i + 1 in args.png_frames and not cv2.imwrite(str(folder / f'{i + 1:06d}.png'), sr):
                    raise OSError('Failed to write frame')
                if writer is None:
                    writer = cv2.VideoWriter(str(folder / 'preview.mp4'), cv2.VideoWriter_fourcc(*'mp4v'),
                                             args.fps, (sr.shape[1], sr.shape[0]))
                writer.write(sr)
            writer.release()
            summary = {k: mean(v) for k, v in rows.items()}
            summary.update({'frames': len(lr), 'seconds_per_frame': seconds / len(lr),
                            'lr_size_wh': [lr[0].shape[1], lr[0].shape[0]]})
            results[method]['per_clip'][clip] = summary
            results[method]['per_frame'][clip] = rows
            print(f'[{time.time() - started:6.0f}s] {clip} {method:12s} sharpness {summary["sharpness"]:.3f} '
                  f'warp_error {summary["warp_error"]:.3f} ({seconds / len(lr):.3f}s/f)', file=sys.stderr, flush=True)
    report = {'clips': args.clips, 'lr_root': args.lr_root,
              'protocol': {'warp_error': 'mean |SR_t - warp(SR_{t-1}, 4*upsample(DIS flow of LR t->t-1))| over '
                                         'forward-backward consistent pixels, 0..255, border crop ' + str(c),
                           'sharpness': 'mean Sobel gradient magnitude of luma, 0..255 scale, border crop ' + str(c),
                           'note': 'no ground truth; both measures are confounded (blur lowers warp_error, '
                                   'noise/ringing raises sharpness); use with visual comparison'},
              'methods': results}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
