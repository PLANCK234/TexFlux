"""EDVR (Wang et al., CVPRW 2019) for x4 video super-resolution, inference only.

The module layout and parameter names follow BasicSR's ``EDVR`` architecture
(https://github.com/XPixelGroup/BasicSR, Apache-2.0), which is also the format
of the official converted checkpoints ``EDVR_L_x4_SR_{REDS,Vimeo90K}_official``.
Modulated deformable convolution (DCNv2) is computed with
``torchvision.ops.deform_conv2d``, the same fallback BasicSR uses, so no custom
CUDA extension has to be compiled. See LICENSE-BasicSR in this directory.

Only the super-resolution configuration is implemented (``hr_in=False``,
``with_predeblur=False``); the deblurring variants of EDVR are not needed here.
"""
import re

import torch
import torch.nn.functional as F
import torchvision
from torch import nn


class ResidualBlockNoBN(nn.Module):
    """conv-ReLU-conv residual block without batch normalisation."""

    def __init__(self, num_feat):
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return x + self.conv2(self.relu(self.conv1(x)))


class DCNv2Pack(nn.Module):
    """Modulated deformable conv whose offsets/masks are predicted from ``feat``.

    ``conv_offset`` outputs ``3 * groups * k * k`` channels: two halves of offsets
    (concatenated, giving the (dy, dx) interleaved layout expected by
    torchvision) followed by the modulation logits.
    """

    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, deformable_groups=8):
        super().__init__()
        self.padding = padding
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, kernel_size, kernel_size))
        self.bias = nn.Parameter(torch.empty(out_channels))
        self.conv_offset = nn.Conv2d(in_channels, deformable_groups * 3 * kernel_size * kernel_size,
                                     kernel_size, 1, padding)

    def forward(self, x, feat):
        o1, o2, mask = torch.chunk(self.conv_offset(feat), 3, dim=1)
        offset = torch.cat((o1, o2), dim=1)
        return torchvision.ops.deform_conv2d(x, offset, self.weight, self.bias, padding=self.padding,
                                             mask=torch.sigmoid(mask))


class PCDAlignment(nn.Module):
    """Pyramid, Cascading and Deformable alignment with three pyramid levels."""

    def __init__(self, num_feat=64, deformable_groups=8):
        super().__init__()
        self.offset_conv1 = nn.ModuleDict()
        self.offset_conv2 = nn.ModuleDict()
        self.offset_conv3 = nn.ModuleDict()
        self.dcn_pack = nn.ModuleDict()
        self.feat_conv = nn.ModuleDict()
        for i in range(3, 0, -1):  # l3: 1/4 size, l2: 1/2 size, l1: full LR size
            level = f'l{i}'
            self.offset_conv1[level] = nn.Conv2d(num_feat * 2, num_feat, 3, 1, 1)
            if i == 3:
                self.offset_conv2[level] = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            else:
                self.offset_conv2[level] = nn.Conv2d(num_feat * 2, num_feat, 3, 1, 1)
                self.offset_conv3[level] = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.dcn_pack[level] = DCNv2Pack(num_feat, num_feat, 3, padding=1, deformable_groups=deformable_groups)
            if i < 3:
                self.feat_conv[level] = nn.Conv2d(num_feat * 2, num_feat, 3, 1, 1)
        self.cas_offset_conv1 = nn.Conv2d(num_feat * 2, num_feat, 3, 1, 1)
        self.cas_offset_conv2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.cas_dcnpack = DCNv2Pack(num_feat, num_feat, 3, padding=1, deformable_groups=deformable_groups)
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)

    def forward(self, nbr_feat_l, ref_feat_l):
        upsampled_offset, upsampled_feat = None, None
        for i in range(3, 0, -1):
            level = f'l{i}'
            offset = torch.cat([nbr_feat_l[i - 1], ref_feat_l[i - 1]], dim=1)
            offset = self.lrelu(self.offset_conv1[level](offset))
            if i == 3:
                offset = self.lrelu(self.offset_conv2[level](offset))
            else:
                offset = self.lrelu(self.offset_conv2[level](torch.cat([offset, upsampled_offset], dim=1)))
                offset = self.lrelu(self.offset_conv3[level](offset))
            feat = self.dcn_pack[level](nbr_feat_l[i - 1], offset)
            if i < 3:
                feat = self.feat_conv[level](torch.cat([feat, upsampled_feat], dim=1))
            if i > 1:
                feat = self.lrelu(feat)
                # Offset features are upsampled to the finer level; doubling keeps
                # their magnitude consistent with the doubled pixel grid.
                upsampled_offset = self.upsample(offset) * 2
                upsampled_feat = self.upsample(feat)
        offset = torch.cat([feat, ref_feat_l[0]], dim=1)
        offset = self.lrelu(self.cas_offset_conv2(self.lrelu(self.cas_offset_conv1(offset))))
        return self.lrelu(self.cas_dcnpack(feat, offset))


class TSAFusion(nn.Module):
    """Temporal and Spatial Attention fusion."""

    def __init__(self, num_feat=64, num_frame=5, center_frame_idx=2):
        super().__init__()
        self.center_frame_idx = center_frame_idx
        self.temporal_attn1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.temporal_attn2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.feat_fusion = nn.Conv2d(num_frame * num_feat, num_feat, 1, 1)
        self.max_pool = nn.MaxPool2d(3, stride=2, padding=1)
        self.avg_pool = nn.AvgPool2d(3, stride=2, padding=1)
        self.spatial_attn1 = nn.Conv2d(num_frame * num_feat, num_feat, 1)
        self.spatial_attn2 = nn.Conv2d(num_feat * 2, num_feat, 1)
        self.spatial_attn3 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.spatial_attn4 = nn.Conv2d(num_feat, num_feat, 1)
        self.spatial_attn5 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.spatial_attn_l1 = nn.Conv2d(num_feat, num_feat, 1)
        self.spatial_attn_l2 = nn.Conv2d(num_feat * 2, num_feat, 3, 1, 1)
        self.spatial_attn_l3 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.spatial_attn_add1 = nn.Conv2d(num_feat, num_feat, 1)
        self.spatial_attn_add2 = nn.Conv2d(num_feat, num_feat, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.last_temporal_attention = None  # (b, t, h, w), kept for analysis only

    def forward(self, aligned_feat):
        b, t, c, h, w = aligned_feat.size()
        # Temporal attention: per-pixel similarity of each aligned frame to the reference.
        embedding_ref = self.temporal_attn1(aligned_feat[:, self.center_frame_idx].clone())
        embedding = self.temporal_attn2(aligned_feat.view(-1, c, h, w)).view(b, t, -1, h, w)
        corr = torch.stack([torch.sum(embedding[:, i] * embedding_ref, 1) for i in range(t)], dim=1)
        corr_prob = torch.sigmoid(corr)  # (b, t, h, w)
        self.last_temporal_attention = corr_prob.detach()
        corr_prob = corr_prob.unsqueeze(2).expand(b, t, c, h, w).contiguous().view(b, -1, h, w)
        aligned_feat = aligned_feat.view(b, -1, h, w) * corr_prob

        feat = self.lrelu(self.feat_fusion(aligned_feat))

        # Spatial attention on a two-level pyramid.
        attn = self.lrelu(self.spatial_attn1(aligned_feat))
        attn = self.lrelu(self.spatial_attn2(torch.cat([self.max_pool(attn), self.avg_pool(attn)], dim=1)))
        attn_level = self.lrelu(self.spatial_attn_l1(attn))
        attn_level = self.lrelu(self.spatial_attn_l2(
            torch.cat([self.max_pool(attn_level), self.avg_pool(attn_level)], dim=1)))
        attn_level = self.upsample(self.lrelu(self.spatial_attn_l3(attn_level)))
        attn = self.lrelu(self.spatial_attn3(attn)) + attn_level
        attn = self.upsample(self.lrelu(self.spatial_attn4(attn)))
        attn = self.spatial_attn5(attn)
        attn_add = self.spatial_attn_add2(self.lrelu(self.spatial_attn_add1(attn)))
        attn = torch.sigmoid(attn)
        return feat * attn * 2 + attn_add


class EDVR(nn.Module):
    """EDVR for x4 SR: input (b, t, 3, h, w) RGB in [0, 1], output (b, 3, 4h, 4w)."""

    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_frame=5, deformable_groups=8,
                 num_extract_block=5, num_reconstruct_block=10, center_frame_idx=None, with_tsa=True):
        super().__init__()
        self.num_frame = num_frame
        self.center_frame_idx = num_frame // 2 if center_frame_idx is None else center_frame_idx
        self.with_tsa = with_tsa
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.feature_extraction = nn.Sequential(*[ResidualBlockNoBN(num_feat) for _ in range(num_extract_block)])
        self.conv_l2_1 = nn.Conv2d(num_feat, num_feat, 3, 2, 1)
        self.conv_l2_2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_l3_1 = nn.Conv2d(num_feat, num_feat, 3, 2, 1)
        self.conv_l3_2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.pcd_align = PCDAlignment(num_feat=num_feat, deformable_groups=deformable_groups)
        if with_tsa:
            self.fusion = TSAFusion(num_feat=num_feat, num_frame=num_frame, center_frame_idx=self.center_frame_idx)
        else:
            self.fusion = nn.Conv2d(num_frame * num_feat, num_feat, 1, 1)
        self.reconstruction = nn.Sequential(*[ResidualBlockNoBN(num_feat) for _ in range(num_reconstruct_block)])
        self.upconv1 = nn.Conv2d(num_feat, num_feat * 4, 3, 1, 1)
        self.upconv2 = nn.Conv2d(num_feat, 64 * 4, 3, 1, 1)
        self.pixel_shuffle = nn.PixelShuffle(2)
        self.conv_hr = nn.Conv2d(64, 64, 3, 1, 1)
        self.conv_last = nn.Conv2d(64, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)

    def forward(self, x):
        b, t, c, h, w = x.size()
        if h % 4 or w % 4:
            raise ValueError('EDVR input height and width must be multiples of 4; pad first')
        if t != self.num_frame:
            raise ValueError(f'Model expects {self.num_frame} frames, got {t}')
        x_center = x[:, self.center_frame_idx].contiguous()

        feat_l1 = self.feature_extraction(self.lrelu(self.conv_first(x.view(-1, c, h, w))))
        feat_l2 = self.lrelu(self.conv_l2_2(self.lrelu(self.conv_l2_1(feat_l1))))
        feat_l3 = self.lrelu(self.conv_l3_2(self.lrelu(self.conv_l3_1(feat_l2))))
        feat_l1 = feat_l1.view(b, t, -1, h, w)
        feat_l2 = feat_l2.view(b, t, -1, h // 2, w // 2)
        feat_l3 = feat_l3.view(b, t, -1, h // 4, w // 4)

        ref_feat_l = [feat_l1[:, self.center_frame_idx].clone(), feat_l2[:, self.center_frame_idx].clone(),
                      feat_l3[:, self.center_frame_idx].clone()]
        aligned = [self.pcd_align([feat_l1[:, i].clone(), feat_l2[:, i].clone(), feat_l3[:, i].clone()], ref_feat_l)
                   for i in range(t)]
        aligned_feat = torch.stack(aligned, dim=1)
        if not self.with_tsa:
            aligned_feat = aligned_feat.view(b, -1, h, w)
        feat = self.fusion(aligned_feat)

        out = self.reconstruction(feat)
        out = self.lrelu(self.pixel_shuffle(self.upconv1(out)))
        out = self.lrelu(self.pixel_shuffle(self.upconv2(out)))
        out = self.conv_last(self.lrelu(self.conv_hr(out)))
        return out + F.interpolate(x_center, scale_factor=4, mode='bilinear', align_corners=False)


def infer_config(state):
    """Derive the EDVR hyper-parameters from checkpoint tensor shapes."""
    num_feat = state['conv_first.weight'].shape[0]
    blocks = lambda prefix: len({int(m.group(1)) for k in state if (m := re.match(rf'{prefix}\.(\d+)\.', k))})
    offset_channels = state['pcd_align.cas_dcnpack.conv_offset.weight'].shape[0]
    kernel = state['pcd_align.cas_dcnpack.weight'].shape[-1]
    with_tsa = 'fusion.temporal_attn1.weight' in state
    fusion_in = state['fusion.feat_fusion.weight' if with_tsa else 'fusion.weight'].shape[1]
    if offset_channels % (3 * kernel * kernel) or fusion_in % num_feat:
        raise ValueError('Checkpoint shapes do not match the EDVR layout')
    return {'num_feat': num_feat, 'num_frame': fusion_in // num_feat,
            'deformable_groups': offset_channels // (3 * kernel * kernel),
            'num_extract_block': blocks('feature_extraction'),
            'num_reconstruct_block': blocks('reconstruction'), 'with_tsa': with_tsa}


def load_edvr(checkpoint, device='cpu'):
    """Strictly load an official BasicSR-format EDVR checkpoint; returns (model, config)."""
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    for key in ('params_ema', 'params', 'state_dict'):
        if isinstance(state, dict) and key in state and isinstance(state[key], dict):
            state = state[key]
            break
    state = {k.removeprefix('module.'): v for k, v in state.items()}
    config = infer_config(state)
    model = EDVR(**config)
    model.load_state_dict(state, strict=True)  # every tensor must match by name and shape
    return model.to(device).eval(), config


def generate_frame_indices(crt_idx, max_frame_num, num_frames, padding='reflection_circle'):
    """Neighbour indices for a sliding window; identical to BasicSR's helper.

    For crt_idx=0, num_frames=5: replicate [0,0,0,1,2], reflection [2,1,0,1,2],
    reflection_circle [4,3,0,1,2], circle [3,4,0,1,2].
    """
    if num_frames % 2 != 1:
        raise ValueError('num_frames must be odd')
    max_frame_num -= 1
    num_pad = num_frames // 2
    indices = []
    for i in range(crt_idx - num_pad, crt_idx + num_pad + 1):
        if i < 0:
            pad_idx = {'replicate': 0, 'reflection': -i, 'reflection_circle': crt_idx + num_pad - i,
                       'circle': num_frames + i}[padding]
        elif i > max_frame_num:
            pad_idx = {'replicate': max_frame_num, 'reflection': max_frame_num * 2 - i,
                       'reflection_circle': (crt_idx - num_pad) - (i - max_frame_num),
                       'circle': i - num_frames}[padding]
        else:
            pad_idx = i
        indices.append(pad_idx)
    return indices


def to_tensor(frames_bgr, device):
    """List of uint8 BGR HxWx3 arrays -> float RGB tensor (1, t, 3, h, w) in [0, 1]."""
    import numpy as np
    stack = np.stack([f[..., ::-1] for f in frames_bgr]).astype(np.float32) / 255.0
    return torch.from_numpy(stack).permute(0, 3, 1, 2).unsqueeze(0).to(device)


def to_uint8_bgr(tensor):
    """(1, 3, H, W) RGB float -> uint8 BGR, using BasicSR's clamp/round convention."""
    image = tensor.squeeze(0).float().clamp_(0, 1).permute(1, 2, 0).cpu().numpy()
    return (image[..., ::-1] * 255.0).round().astype('uint8')


def _forward_padded(model, x):
    """Run EDVR on (1, t, 3, h, w), reflect-padding h and w to multiples of 4."""
    b, t, c, h, w = x.shape
    pad_h, pad_w = (-h) % 4, (-w) % 4
    if pad_h or pad_w:
        x = F.pad(x.reshape(b * t, c, h, w), (0, pad_w, 0, pad_h), mode='reflect').view(b, t, c, h + pad_h, w + pad_w)
    return model(x)[..., :4 * h, :4 * w]


@torch.inference_mode()
def edvr_window(model, window_bgr, device, tile=0, tile_pad=16):
    """Super-resolve the centre frame of one window of LR BGR uint8 frames.

    ``tile`` > 0 processes LR tiles of that size with ``tile_pad`` pixels of
    context on each side (only the tile interior is kept), bounding GPU memory
    for large inputs. The benchmarks here use full frames (``tile=0``).
    """
    x = to_tensor(window_bgr, device)
    h, w = x.shape[-2:]
    if not tile or (h <= tile and w <= tile):
        return to_uint8_bgr(_forward_padded(model, x))
    out = torch.empty(1, 3, 4 * h, 4 * w, device=x.device)
    for y0 in range(0, h, tile):
        for x0 in range(0, w, tile):
            y1, x1 = min(y0 + tile, h), min(x0 + tile, w)
            py0, px0 = max(y0 - tile_pad, 0), max(x0 - tile_pad, 0)
            py1, px1 = min(y1 + tile_pad, h), min(x1 + tile_pad, w)
            sr = _forward_padded(model, x[..., py0:py1, px0:px1])
            out[..., 4 * y0:4 * y1, 4 * x0:4 * x1] = sr[..., 4 * (y0 - py0):4 * (y1 - py0), 4 * (x0 - px0):4 * (x1 - px0)]
    return to_uint8_bgr(out)


def edvr_sequence(model, frames_bgr, device, padding='reflection_circle', indices_fn=None, tile=0):
    """Yield one SR frame per LR frame of an in-memory sequence.

    ``indices_fn(i, n)`` may override the window (used for ablations).
    """
    n = len(frames_bgr)
    for i in range(n):
        idx = indices_fn(i, n) if indices_fn else generate_frame_indices(i, n, model.num_frame, padding)
        yield edvr_window(model, [frames_bgr[j] for j in idx], device, tile=tile)
