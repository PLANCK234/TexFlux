"""Run the official STAR (I2VGen-XL based) network from a clone of https://github.com/NJU-PCALab/STAR.

The network, noise schedule and sampler are imported unchanged from the clone (``STAR_ROOT``); only three dependencies
that do not exist for this Python/PyTorch are replaced before import:

* xformers.ops.memory_efficient_attention -> torch scaled_dot_product_attention (same operation);
* fairscale checkpoint_wrapper -> torch.utils.checkpoint when gradients are needed, otherwise a pass-through;
* open_clip -> not needed, the text embeddings are computed once by ``text_embed.py``.
"""
import json
import os
import random
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

EXTS = {'.png', '.jpg', '.jpeg'}


def _install_shims():
    def attention(q, k, v, attn_bias=None, op=None):
        if attn_bias is not None:
            raise NotImplementedError
        return F.scaled_dot_product_attention(q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1)).squeeze(1)

    def checkpoint_wrapper(module, *_args, **_kwargs):
        from torch.utils.checkpoint import checkpoint

        def call(*a):
            if torch.is_grad_enabled():
                return checkpoint(module, *a, use_reentrant=False)
            return module(*a)
        return call

    xf, ops = types.ModuleType('xformers'), types.ModuleType('xformers.ops')
    ops.memory_efficient_attention = attention
    xf.ops = ops
    fs, fnn, fck = (types.ModuleType(n) for n in ('fairscale', 'fairscale.nn', 'fairscale.nn.checkpoint'))
    fck.checkpoint_wrapper = checkpoint_wrapper
    sys.modules.update({'xformers': xf, 'xformers.ops': ops, 'fairscale': fs, 'fairscale.nn': fnn,
                        'fairscale.nn.checkpoint': fck, 'open_clip': types.ModuleType('open_clip')})


def import_star():
    root = os.environ['STAR_ROOT']
    if root not in sys.path:
        import diffusers  # noqa: F401  (probes for a real xformers, so it must come before the shim)
        from diffusers import AutoencoderKLTemporalDecoder  # noqa: F401
        _install_shims()
        sys.path.insert(0, root)
    from video_to_video.modules.unet_v2v import ControlledV2VUNet
    from video_to_video.diffusion.diffusion_sdedit import GaussianDiffusion
    from video_to_video.diffusion.schedules_sdedit import noise_schedule
    return ControlledV2VUNet, GaussianDiffusion, noise_schedule


def load_unet(path, device):
    """Strict load of a (half precision) STAR checkpoint."""
    unet_cls, _, _ = import_star()
    state = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
    state = state.get('state_dict', state)
    with torch.device('meta'):
        model = unet_cls()
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    if missing or unexpected:
        raise RuntimeError(f'missing {missing[:8]} ({len(missing)}), unexpected {unexpected[:8]} ({len(unexpected)})')
    left = [n for n, t in [*model.named_parameters(), *model.named_buffers()] if t.is_meta]
    if left:
        raise RuntimeError(f'not initialised: {left[:8]}')
    return model.half().to(device).eval().requires_grad_(False)


def load_vae(folder, device):
    from diffusers import AutoencoderKLTemporalDecoder
    from safetensors.torch import load_file
    config = json.loads((Path(folder) / 'vae_config.json').read_text())
    vae = AutoencoderKLTemporalDecoder.from_config(config)
    vae.load_state_dict(load_file(str(Path(folder) / 'vae.fp16.safetensors')), strict=True)
    return vae.float().to(device).eval().requires_grad_(False)  # official code also runs it as float32 + autocast


def make_diffusion():
    _, diff_cls, schedule = import_star()
    return diff_cls(sigmas=schedule(schedule='logsnr_cosine_interp', n=1000, zero_terminal_snr=True,
                                    scale_min=2.0, scale_max=4.0))


def bgr_to_video(frames, device='cpu'):
    """List of uint8 BGR -> (f, 3, h, w) RGB in [-1, 1]."""
    x = torch.from_numpy(np.stack([f[..., ::-1] for f in frames]).copy()).permute(0, 3, 1, 2)
    return x.to(device).float().div(127.5).sub(1.0)


def video_to_bgr(x):
    x = x.clamp(-1, 1).add(1).mul(127.5).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
    return [f[..., ::-1].copy() for f in x]


def adain(target, source, eps=1e-5):
    """Official per-frame colour fix: match each channel's mean/std to the (low-resolution) input."""
    tm, ts = target.mean((2, 3), keepdim=True), (target.flatten(2).var(2) + eps).sqrt()[..., None, None]
    sm, ss = source.mean((2, 3), keepdim=True), (source.flatten(2).var(2) + eps).sqrt()[..., None, None]
    return (target - tm) / ts * ss + sm


def sliding_windows(length, window, overlap):
    """Official chunking (video_to_video_model.sliding_windows_1d)."""
    stride, ind, coords = window - overlap, 0, []
    while ind < length:
        if ind + window * 1.25 >= length:
            coords.append((ind, length))
            break
        coords.append((ind, ind + window))
        ind += stride
    return coords


def official_pad(h, w):
    """(left, right, top, bottom) as video_to_video_model.pad_to_fit."""
    if h <= 720:
        top, bottom = (720 - h) // 2, 720 - h - (720 - h) // 2
    else:
        top, bottom = 0, int((h + 48) // 64 * 64) + 16 - h
    if w <= 1280:
        left, right = (1280 - w) // 2, 1280 - w - (1280 - w) // 2
    else:
        left, right = 0, int(w // 64 * 64) + 64 - w
    return left, right, top, bottom


class Star:
    def __init__(self, weights, vae_dir, embeds, device='cuda'):
        self.device = device
        self.unet = load_unet(weights, device)
        self.vae = load_vae(vae_dir, device)
        self.diffusion = make_diffusion()
        data = np.load(embeds)
        self.embeds = {k: torch.from_numpy(data[k]).to(device) for k in data.files}

    @torch.no_grad()
    def encode(self, video):
        z = [self.vae.encode(video[i:i + 1].to(self.device)).latent_dist.sample() for i in range(len(video))]
        return torch.cat(z).permute(1, 0, 2, 3)[None] * self.vae.config.scaling_factor

    @torch.no_grad()
    def decode(self, z, chunk=3):
        z = z[0].permute(1, 0, 2, 3) / self.vae.config.scaling_factor
        out = []
        with torch.autocast('cuda', dtype=torch.float16):
            for i in range(0, len(z), chunk):
                part = z[i:i + chunk]
                out.append(self.vae.decode(part, num_frames=len(part)).sample.float().cpu())
        return torch.cat(out)

    @torch.no_grad()
    def enhance(self, cond_hr, color_ref, init_hr=None, prompt='positive', noise_levels=900, steps=15,
                solver_mode='fast', cfg=7.5, chunk=32, seed=666):
        """``cond_hr``: (f,3,H,W) in [-1,1] already at output size (the ControlNet hint).

        ``init_hr``: video noised to ``noise_levels`` as the sampling start (default: cond_hr, as official).
        ``color_ref``: video for the AdaIN colour fix (official: LR input); None disables it.
        """
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        f, _, h, w = cond_hr.shape
        pad = official_pad(h, w)
        hint = self.encode(F.pad(cond_hr, pad, value=1))
        init = hint if init_hr is None else self.encode(F.pad(init_hr, pad, value=1))
        t = torch.LongTensor([noise_levels - 1]).to(self.device)
        windows = sliding_windows(f, chunk, int(chunk * 0.5)) if f > chunk else None
        kwargs = [{'y': self.embeds[prompt]}, {'y': self.embeds['negative']}, {'hint': hint}]
        with torch.autocast('cuda', dtype=torch.float16):
            noised = self.diffusion.diffuse(init, t)
            z = self.diffusion.sample_sr(noise=noised, model=self.unet, model_kwargs=kwargs, guide_scale=cfg,
                                         guide_rescale=0.2, solver='dpmpp_2m_sde', solver_mode=solver_mode, steps=steps,
                                         t_max=noise_levels - 1, t_min=0, discretization='trailing',
                                         chunk_inds=windows)
        torch.cuda.empty_cache()
        out = self.decode(z)[:, :, pad[2]:pad[2] + h, pad[0]:pad[0] + w]
        if color_ref is not None:
            out = adain(out.clamp(-1, 1).add(1) / 2, color_ref.to(out).add(1) / 2).clamp(0, 1) * 2 - 1
        return out


def read_dir(path):
    files = sorted(p for p in Path(path).iterdir() if p.suffix.lower() in EXTS)
    if not files:
        raise ValueError(f'No frames in {path}')
    images = [cv2.imread(str(f), cv2.IMREAD_COLOR) for f in files]
    if any(i is None for i in images):
        raise ValueError(f'Unreadable frame in {path}')
    return images
