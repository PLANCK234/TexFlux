"""Evaluate seven-frame Vimeo outputs against the available im4 HR target."""
import argparse
import json
from pathlib import Path

import cv2
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', type=Path, required=True, help='HR target im4.png')
    parser.add_argument('--method', nargs=2, action='append', metavar=('LABEL', 'OUTPUT_DIR'), required=True)
    parser.add_argument('--crop', type=int, default=4)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.crop < 0:
        parser.error('crop must be nonnegative')
    if len({label for label, _ in args.method}) != len(args.method):
        parser.error('method labels must be unique')
    target = cv2.imread(str(args.target), cv2.IMREAD_COLOR)
    if target is None:
        raise ValueError(f'Cannot read target: {args.target}')
    metrics = {}
    for label, folder in args.method:
        files = sorted(Path(folder).glob('[0-9][0-9][0-9][0-9][0-9][0-9].png'))
        if len(files) != 7:
            raise ValueError(f'{folder} must contain exactly seven output frames')
        image = cv2.imread(str(files[3]), cv2.IMREAD_COLOR)
        if image is None or image.shape != target.shape:
            raise ValueError(f'Output dimensions mismatch for {label}')
        c = args.crop
        a, b = (image[c:-c, c:-c], target[c:-c, c:-c]) if c else (image, target)
        if min(a.shape[:2]) < 7:
            raise ValueError('Metric area must be at least 7 x 7 pixels')
        psnr = float(peak_signal_noise_ratio(b, a, data_range=255))
        metrics[label] = {'psnr_db': psnr if psnr != float('inf') else None,
                          'ssim': float(structural_similarity(b, a, channel_axis=2, data_range=255))}
    result = {'target': str(args.target), 'target_frame': 'im4', 'output_frame_index': 4,
              'crop_pixels_per_edge': args.crop, 'color_space': 'RGB channel average',
              'psnr_infinity': 'null', 'methods': metrics}
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
