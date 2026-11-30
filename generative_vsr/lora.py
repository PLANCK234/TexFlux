"""Minimal LoRA for STAR's temporal attention (Hu et al., ICLR 2022).

Wraps to_q/to_k/to_v/to_out[0] of every attention inside a TemporalTransformer: y = W x + scale * B(A x), B = 0 at start, so
the model is unchanged before training. Base weights stay frozen in half precision; A and B are float32.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    def __init__(self, base, rank, scale=1.0):
        super().__init__()
        self.base, self.scale = base, scale
        device = base.weight.device
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, device=device, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x):
        y = self.base(x)
        delta = F.linear(F.linear(x.to(self.lora_a.dtype), self.lora_a), self.lora_b)
        return y + self.scale * delta.to(y.dtype)


def inject(unet, rank=16, scale=1.0, parts=('unet',)):
    """Insert LoRA layers; ``parts``: 'unet' (denoiser) and/or 'control' (VideoControlNet)."""
    from video_to_video.modules.unet_v2v import MemoryEfficientCrossAttention, TemporalTransformer
    count = 0
    for name, module in unet.named_modules():
        if not isinstance(module, TemporalTransformer):
            continue
        if ('control' if name.startswith('VideoControlNet') else 'unet') not in parts:
            continue
        for attn in [m for m in module.modules() if isinstance(m, MemoryEfficientCrossAttention)]:
            for key in ('to_q', 'to_k', 'to_v'):
                setattr(attn, key, LoRALinear(getattr(attn, key), rank, scale))
            attn.to_out[0] = LoRALinear(attn.to_out[0], rank, scale)
            count += 4
    return count


def lora_parameters(unet):
    return {n: p for n, p in unet.named_parameters() if 'lora_' in n}


def save_lora(unet, path, meta):
    torch.save({'meta': meta, 'state': {n: p.detach().cpu() for n, p in lora_parameters(unet).items()}}, path)


def load_lora(unet, path, scale=1.0):
    data = torch.load(path, map_location='cpu', weights_only=True)
    inject(unet, data['meta']['rank'], scale, tuple(data['meta']['parts']))
    params = lora_parameters(unet)
    if set(params) != set(data['state']):
        raise RuntimeError('LoRA keys do not match')
    for n, v in data['state'].items():
        params[n].data.copy_(v)
    unet.requires_grad_(False)
