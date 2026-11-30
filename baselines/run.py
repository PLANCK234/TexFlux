"""Video SR baselines. See README.md for invocation and metric conventions."""
import argparse
import json
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}


def frames(path):
    path = Path(path)
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.suffix.lower() in EXTENSIONS)
        if not files:
            raise ValueError(f'No image frames in {path}')
        for file in files:
            image = cv2.imread(str(file), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f'Cannot read {file}')
            yield image
    else:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise ValueError(f'Cannot open video {path}')
        try:
            while True:
                ok, image = cap.read()
                if not ok:
                    break
                yield image
        finally:
            cap.release()


def temporal(images, weights):
    """Weighted window with replicated endpoints; streaming memory O(window)."""
    iterator = iter(images)
    first = next(iterator, None)
    if first is None:
        return
    radius = len(weights) // 2
    window = deque([first] * (radius + 1))
    last = first
    future_count = 0
    for _ in range(radius):
        new = next(iterator, None)
        if new is not None:
            last = new
            future_count += 1
        window.append(last)
    while True:
        yield np.clip(np.rint(sum(w * f.astype(np.float32) for w, f in zip(weights, window))), 0, 255).astype(np.uint8)
        new = next(iterator, None)
        if new is None:
            break
        last = new
        window.popleft()
        window.append(new)
    for _ in range(future_count):
        window.popleft()
        window.append(last)
        yield np.clip(np.rint(sum(w * f.astype(np.float32) for w, f in zip(weights, window))), 0, 255).astype(np.uint8)


def load_edsr(checkpoint, scale, device):
    import torch
    from edsr import EDSR, convert_basicsr_state_dict
    model = EDSR(scale).to(device)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    if isinstance(state, dict):
        for container_key in ('params', 'params_ema', 'state_dict'):
            if container_key in state:
                state = state[container_key]
                break
    state = {key.removeprefix('module.'): value for key, value in state.items()}
    state = convert_basicsr_state_dict(state, model)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def infer_edsr(frame, model, device):
    import torch
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(rgb.copy()).permute(2, 0, 1).unsqueeze(0).float().to(device)
    with torch.inference_mode():
        result = model(x).clamp(0, 255).round().byte().squeeze(0).permute(1, 2, 0).cpu().numpy()
    return cv2.cvtColor(result, cv2.COLOR_RGB2BGR)


def resize(frame, scale, method):
    return cv2.resize(frame, None, fx=scale, fy=scale, interpolation=method)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', required=True, help='Video file or lexically sorted image directory')
    p.add_argument('--output', required=True, help='New or empty output directory')
    p.add_argument('--method', choices=['bicubic', 'lanczos', 'temporal', 'edsr'], required=True)
    p.add_argument('--scale', type=int, choices=[2, 3, 4], default=4)
    p.add_argument('--checkpoint', help='Official EDSR baseline .pt checkpoint, required for edsr')
    p.add_argument('--device', default='cpu', help='PyTorch device, e.g. cpu or cuda')
    p.add_argument('--weights', default='1,2,1', help='Odd number of nonnegative temporal weights')
    p.add_argument('--unsharp', type=float, default=0, help='Unsharp strength, e.g. 0.3; temporal only')
    p.add_argument('--gt', help='Aligned HR video or image directory for PSNR and SSIM')
    p.add_argument('--crop', type=int, default=0, help='HR pixels cropped per edge before metrics')
    p.add_argument('--fps', type=float, help='Write preview.mp4 at this frame rate (no audio)')
    args = p.parse_args()
    if args.crop < 0 or args.unsharp < 0 or (args.fps is not None and args.fps <= 0):
        p.error('crop and unsharp must be nonnegative; fps must be positive')
    if args.method == 'edsr' and not args.checkpoint:
        p.error('--checkpoint is required for edsr')
    if args.unsharp and args.method != 'temporal':
        p.error('--unsharp is supported only for temporal')
    try:
        weights = np.array([float(v) for v in args.weights.split(',')], dtype=np.float64)
    except ValueError:
        p.error('weights must be comma-separated numbers')
    if len(weights) % 2 != 1 or not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        p.error('weights must be an odd number of finite nonnegative values with positive sum')
    weights /= weights.sum()
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise ValueError('Output directory must be new or empty; refusing to overwrite results')
    output.mkdir(parents=True, exist_ok=True)
    model = load_edsr(args.checkpoint, args.scale, args.device) if args.method == 'edsr' else None
    source = frames(args.input)
    if args.method == 'edsr':
        result_frames = (infer_edsr(frame, model, args.device) for frame in source)
    else:
        interpolation = cv2.INTER_LANCZOS4 if args.method == 'lanczos' else cv2.INTER_CUBIC
        result_frames = (resize(frame, args.scale, interpolation) for frame in source)
        if args.method == 'temporal':
            result_frames = temporal(result_frames, weights)
    gt = iter(frames(args.gt)) if args.gt else None
    rows, writer, count, start = [], None, 0, time.perf_counter()
    input_shape = None
    try:
        for count, image in enumerate(result_frames, 1):
            if input_shape is None:
                input_shape = image.shape
            elif image.shape != input_shape:
                raise ValueError('All input frames must have the same size')
            if args.unsharp:
                image = cv2.addWeighted(image, 1 + args.unsharp, cv2.GaussianBlur(image, (0, 0), 1), -args.unsharp, 0)
            if gt is not None:
                reference = next(gt, None)
                if reference is None or reference.shape != image.shape:
                    raise ValueError(f'Ground truth missing or dimensions mismatch at frame {count}')
                c = args.crop
                a, b = (image[c:-c, c:-c], reference[c:-c, c:-c]) if c else (image, reference)
                if min(a.shape[:2]) < 7:
                    raise ValueError('Metric region must be at least 7 x 7 pixels')
                psnr = float(peak_signal_noise_ratio(b, a, data_range=255))
                rows.append({'frame': count, 'psnr_db': psnr if np.isfinite(psnr) else None,
                             'ssim': float(structural_similarity(b, a, channel_axis=2, data_range=255))})
            if not cv2.imwrite(str(output / f'{count:06d}.png'), image):
                raise OSError('Failed to write output frame')
            if args.fps:
                if writer is None:
                    writer = cv2.VideoWriter(str(output / 'preview.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), args.fps, (image.shape[1], image.shape[0]))
                    if not writer.isOpened():
                        raise OSError('Unable to open MP4 writer')
                writer.write(image)
        if count == 0:
            raise ValueError('Input contains no readable frames')
        if gt is not None and next(gt, None) is not None:
            raise ValueError('Ground truth has more frames than input')
    finally:
        if writer is not None:
            writer.release()
    elapsed = time.perf_counter() - start
    summary = {'method': args.method, 'scale': args.scale, 'frames': count, 'elapsed_seconds': elapsed,
               'frames_per_second_including_io_and_metrics': count / elapsed, 'crop_pixels': args.crop,
               'temporal_weights': weights.tolist() if args.method == 'temporal' else None,
               'unsharp_strength': args.unsharp, 'metrics_color_space': 'RGB (equivalent BGR channel average)',
               'mean_psnr_db': (sum(r['psnr_db'] for r in rows) / len(rows) if rows and all(r['psnr_db'] is not None for r in rows) else None),
               'mean_ssim': (sum(r['ssim'] for r in rows) / len(rows) if rows else None), 'per_frame': rows}
    (output / 'metrics.json').write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({k: v for k, v in summary.items() if k != 'per_frame'}, indent=2))


if __name__ == '__main__':
    main()
