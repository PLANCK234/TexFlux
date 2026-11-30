"""Real-ESRGAN x4plus (RRDBNet, official weights) on folders of LR frames: the non-diffusion, degradation-aware baseline.

Frame by frame, no temporal information. Weights: RealESRGAN_x4plus.pth, sha256 4fa0d389...d682f1, loaded strictly ('params_ema').
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import torch
from torch import nn
from torch.nn import functional as F

SHA256 = '4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1'


class DenseBlock(nn.Module):
    def __init__(self, nf=64, gc=32):
        super().__init__()
        for i in range(1, 6):
            setattr(self, f'conv{i}', nn.Conv2d(nf + (i - 1) * gc, gc if i < 5 else nf, 3, 1, 1))

    def forward(self, x):
        feats = [x]
        for i in range(1, 5):
            feats.append(F.leaky_relu(getattr(self, f'conv{i}')(torch.cat(feats, 1)), 0.2))
        return x + 0.2 * self.conv5(torch.cat(feats, 1))


class RRDB(nn.Module):
    def __init__(self):
        super().__init__()
        self.rdb1, self.rdb2, self.rdb3 = DenseBlock(), DenseBlock(), DenseBlock()

    def forward(self, x):
        return x + 0.2 * self.rdb3(self.rdb2(self.rdb1(x)))


class RRDBNet(nn.Module):
    def __init__(self, blocks=23):
        super().__init__()
        self.conv_first = nn.Conv2d(3, 64, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB() for _ in range(blocks)])
        for name, out in (('conv_body', 64), ('conv_up1', 64), ('conv_up2', 64), ('conv_hr', 64), ('conv_last', 3)):
            setattr(self, name, nn.Conv2d(64, out, 3, 1, 1))

    def forward(self, x):
        x = self.conv_first(x)
        x = x + self.conv_body(self.body(x))
        for conv in (self.conv_up1, self.conv_up2):
            x = F.leaky_relu(conv(F.interpolate(x, scale_factor=2, mode='nearest')), 0.2)
        return self.conv_last(F.leaky_relu(self.conv_hr(x), 0.2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lr-root', type=Path, required=True)
    p.add_argument('--clips', nargs='+', required=True)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--out-root', type=Path, required=True)
    p.add_argument('--max-frames', type=int)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    if hashlib.sha256(args.weights.read_bytes()).hexdigest() != SHA256:
        p.error('unexpected checkpoint hash')
    net = RRDBNet().eval().to(args.device)
    net.load_state_dict(torch.load(args.weights, map_location='cpu', weights_only=True)['params_ema'], strict=True)
    for clip in args.clips:
        out = args.out_root / clip
        if (out / 'run.json').exists():
            print(clip, 'already done')
            continue
        out.mkdir(parents=True, exist_ok=True)
        files = sorted(f for f in (args.lr_root / clip).iterdir() if f.suffix.lower() in {'.png', '.jpg'})[:args.max_frames]
        t = time.time()
        for i, f in enumerate(files, 1):
            x = torch.from_numpy(cv2.imread(str(f), cv2.IMREAD_COLOR)[..., ::-1].copy()).to(args.device).permute(2, 0, 1)[None] / 255
            with torch.inference_mode():
                y = net(x)[0]
            y = (y.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
            cv2.imwrite(str(out / f'{i:06d}.png'), y[..., ::-1])
        (out / 'run.json').write_text(json.dumps({'frames': len(files), 'seconds_per_frame_with_io': (time.time() - t) / len(files)}) + '\n')
        print(clip, len(files), f'frames, {(time.time() - t) / len(files):.2f} s/frame', flush=True)


if __name__ == '__main__':
    main()
