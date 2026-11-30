"""EDSR baseline compatible with the authors' and BasicSR r16f64 checkpoints.

Architecture follows https://github.com/sanghyun-son/EDSR-PyTorch (MIT).
"""
import re

import torch
from torch import nn


def conv(in_channels, out_channels):
    return nn.Conv2d(in_channels, out_channels, 3, padding=1)


class MeanShift(nn.Conv2d):
    def __init__(self, sign):
        super().__init__(3, 3, 1)
        self.weight.data.copy_(torch.eye(3).view(3, 3, 1, 1))
        self.bias.data.copy_(sign * 255 * torch.tensor([0.4488, 0.4371, 0.4040]))
        for parameter in self.parameters():
            parameter.requires_grad = False


class ResBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(conv(64, 64), nn.ReLU(True), conv(64, 64))

    def forward(self, x):
        return x + self.body(x)


class EDSR(nn.Module):
    def __init__(self, scale):
        super().__init__()
        if scale not in (2, 3, 4):
            raise ValueError('EDSR supports scales 2, 3, and 4')
        self.sub_mean, self.add_mean = MeanShift(-1), MeanShift(1)
        self.head = nn.Sequential(conv(3, 64))
        self.body = nn.Sequential(*[ResBlock() for _ in range(16)], conv(64, 64))
        upsample = []
        for factor in ([2, 2] if scale == 4 else [scale]):
            upsample.extend([conv(64, 64 * factor * factor), nn.PixelShuffle(factor)])
        self.tail = nn.Sequential(nn.Sequential(*upsample), conv(64, 3))

    def forward(self, x):
        x = self.head(self.sub_mean(x))
        return self.add_mean(self.tail(self.body(x) + x))


def convert_basicsr_state_dict(state, model):
    """Map BasicSR EDSR baseline keys to this model, without dropping weights.

    BasicSR normalizes input to [0, 1] then multiplies by 255 internally;
    this model accepts [0, 255] directly and uses equivalent mean shifts.
    Only the fixed mean-shift tensors are supplied by the model itself.
    """
    if 'conv_first.weight' not in state:
        return state
    target = model.state_dict()
    converted = {key: target[key] for key in (
        'sub_mean.weight', 'sub_mean.bias', 'add_mean.weight', 'add_mean.bias')}
    for key, value in state.items():
        if key.startswith('conv_first.'):
            mapped = 'head.0.' + key[len('conv_first.'):]
        elif key.startswith('conv_after_body.'):
            mapped = 'body.16.' + key[len('conv_after_body.'):]
        elif key.startswith('conv_last.'):
            mapped = 'tail.1.' + key[len('conv_last.'):]
        elif key.startswith('upsample.'):
            mapped = 'tail.0.' + key[len('upsample.'):]
        else:
            match = re.fullmatch(r'body\.(\d+)\.conv([12])\.(weight|bias)', key)
            if not match or int(match.group(1)) >= 16:
                raise ValueError(f'Unrecognized BasicSR EDSR parameter: {key}')
            layer = '0' if match.group(2) == '1' else '2'
            mapped = f'body.{match.group(1)}.body.{layer}.{match.group(3)}'
        if mapped not in target or mapped in converted:
            raise ValueError(f'Invalid or duplicate EDSR parameter mapping: {key} -> {mapped}')
        converted[mapped] = value
    return converted
