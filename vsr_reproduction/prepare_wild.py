"""Turn a self-recorded phone video into the two wild-video test inputs.

Protocol A (synthetic x4, has ground truth):
    hr/<name>/      original frames (ground truth), lossless PNG
    lr_bi/<name>/   MATLAB-bicubic x1/4 of each frame, i.e. the same BI degradation
                    as REDS/Vimeo, so full-reference metrics are possible
Protocol B (real degradation, no ground truth):
    lr_crop/<name>/ a native-resolution crop (default: the central 480x270
                    region), fed to the x4 methods as-is. It keeps the camera's
                    real noise, ISP smoothing, compression and motion blur, like
                    a 4x digital zoom.

Frames are numbered 000001.png... A meta.json records the source, frame rate and crop.
"""
import argparse
import json
from pathlib import Path

import cv2

from metrics import matlab_imresize


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video', type=Path, required=True)
    p.add_argument('--name', required=True)
    p.add_argument('--out-root', type=Path, required=True)
    p.add_argument('--crop', default='center',
                   help="'center' or x,y,w,h in native pixels (EDVR pads sizes that are not multiples of 4)")
    p.add_argument('--crop-size', default='480x270', help='Size of the centre crop')
    p.add_argument('--max-frames', type=int)
    args = p.parse_args()
    folders = {k: args.out_root / k / args.name for k in ('hr', 'lr_bi', 'lr_crop')}
    for folder in folders.values():
        if folder.exists() and any(folder.iterdir()):
            raise FileExistsError(f'{folder} is not empty')
        folder.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise ValueError(f'Cannot open {args.video}')
    fps = cap.get(cv2.CAP_PROP_FPS)
    count, box = 0, None
    while args.max_frames is None or count < args.max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        if h % 4 or w % 4:
            raise ValueError(f'Frame size {w}x{h} is not divisible by 4')
        if box is None:
            if args.crop == 'center':
                cw, ch = (int(v) for v in args.crop_size.lower().split('x'))
                box = ((w - cw) // 2, (h - ch) // 2, cw, ch)
            else:
                box = tuple(int(v) for v in args.crop.split(','))
            x, y, cw, ch = box
            if x < 0 or y < 0 or x + cw > w or y + ch > h or min(cw, ch) < 16:
                raise ValueError(f'Invalid crop {box} for {w}x{h}')
        count += 1
        x, y, cw, ch = box
        name = f'{count:06d}.png'
        for key, image in (('hr', frame), ('lr_bi', matlab_imresize(frame, 0.25, True)),
                           ('lr_crop', frame[y:y + ch, x:x + cw])):
            if not cv2.imwrite(str(folders[key] / name), image):
                raise OSError(f'Failed to write {key}/{name}')
    cap.release()
    if count == 0:
        raise ValueError('No frames decoded')
    meta = {'source': str(args.video), 'frames': count, 'fps': fps, 'hr_size_wh': [w, h],
            'lr_bi_size_wh': [w // 4, h // 4], 'crop_xywh': list(box),
            'lr_bi': 'MATLAB-compatible bicubic x1/4, uint8 after each axis pass (as REDS)',
            'lr_crop': 'native-resolution crop, no resampling'}
    (args.out_root / f'{args.name}_meta.json').write_text(json.dumps(meta, indent=1) + '\n', encoding='utf-8')
    print(json.dumps(meta, indent=1))


if __name__ == '__main__':
    main()
