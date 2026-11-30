"""TecoGAN (Chu et al., ACM TOG 2020) inference in PyTorch, ported from the official TF1 code.

The official release (https://github.com/thunil/TecoGAN, Apache-2.0) is a
TensorFlow 1.x graph; the GPU server we used provides its checkpoint but no TF1 and
no GPU build for this CUDA. This module re-implements the inference graph of
``main.py --mode inference`` operation by operation so the official weights run
on the A6000, and is checked against the original TF graph by
``tecogan_verify_tf.py`` (run where TensorFlow is installed).

Recurrent FRVSR-style generator, x4:
  * FNet: (previous LR, current LR) -> LR flow (tanh * 24 px), legacy-bilinear x4
    upscaled (values x4) and used to warp the previous *output* (dense_image_warp);
  * generator: [current LR, space_to_depth(warped previous output, 4)] (51 ch)
    -> conv -> 16 residual blocks -> 2 transposed convs (x2 each) -> conv
    -> + bicubic x4 of the current LR.
Conventions reproduced exactly: RGB in [0, 1]; TF 'SAME' padding; slim max-pool
'VALID'; TF1 legacy (no half-pixel offset) bilinear and Catmull-Rom (a = -0.75)
bicubic; TF space_to_depth channel order; symmetric flow padding; the five
reversed warm-up frames ``frames[5:0:-1]``; and saving with
``np.clip(x * 255, 0, 255).astype(uint8)`` (truncation, as in ``save_img``).
"""
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

# ---------------------------------------------------------------- TF1-compatible ops


def resize_bilinear_legacy(x, out_h, out_w):
    """tf.image.resize_bilinear(align_corners=False, half_pixel_centers=False): src = dst * in/out."""
    _, _, h, w = x.shape

    def axis(n_out, n_in):
        pos = torch.arange(n_out, device=x.device, dtype=torch.float32) * (n_in / n_out)
        lo = torch.floor(pos).long().clamp_(max=n_in - 1)
        hi = (lo + 1).clamp_(max=n_in - 1)
        return lo, hi, (pos - lo.float())

    y0, y1, wy = axis(out_h, h)
    x0, x1, wx = axis(out_w, w)
    top = x[:, :, y0]
    bottom = x[:, :, y1]
    wx_ = wx.view(1, 1, 1, -1)
    top = top[..., x0] + (top[..., x1] - top[..., x0]) * wx_
    bottom = bottom[..., x0] + (bottom[..., x1] - bottom[..., x0]) * wx_
    return top + (bottom - top) * wy.view(1, 1, -1, 1)


_R = 0.75
_MAT = np.float32([[0, 1, 0, 0], [-_R, 0, _R, 0], [2 * _R, _R - 3, 3 - 2 * _R, -_R], [-_R, 2 - _R, _R - 2, _R]])
_BICUBIC_W = [np.float32([1.0, t, t * t, t * t * t]).dot(_MAT) for t in (0.0, 0.25, 0.5, 0.75)]


def bicubic_four(x):
    """ops.bicubic_four: x4 Catmull-Rom (r=0.75) with replicated borders, == TF<=1.13 resize_bicubic."""
    b, c, h, w = x.shape
    p = torch.cat([x[:, :, :1], x, x[:, :, -1:], x[:, :, -1:]], dim=2)          # pad top 1, bottom 2
    p = torch.cat([p[..., :1], p, p[..., -1:], p[..., -1:]], dim=3)             # pad left 1, right 2
    rows = [p[:, :, i:i + h] for i in range(4)]
    ys = [sum(float(wt[k]) * rows[k] for k in range(4)) for wt in _BICUBIC_W]   # each (b,c,h,w+3)
    y = torch.stack(ys, dim=3).reshape(b, c, h * 4, w + 3)
    cols = [y[..., j:j + w] for j in range(4)]
    xs = [sum(float(wt[k]) * cols[k] for k in range(4)) for wt in _BICUBIC_W]   # each (b,c,4h,w)
    return torch.stack(xs, dim=4).reshape(b, c, h * 4, w * 4)


def space_to_depth_tf(x, block):
    """tf.space_to_depth channel order: (dy, dx, c)."""
    b, c, h, w = x.shape
    x = x.view(b, c, h // block, block, w // block, block).permute(0, 3, 5, 1, 2, 4)
    return x.reshape(b, block * block * c, h // block, w // block)


def pad_symmetric_end(x, pad_h, pad_w):
    """tf.pad(..., [[0,0],[0,ph],[0,pw],[0,0]], 'SYMMETRIC') (edge row/column repeated)."""
    if pad_h:
        idx = torch.cat([torch.arange(x.shape[2]), torch.arange(x.shape[2] - 1, x.shape[2] - 1 - pad_h, -1)])
        x = x[:, :, idx.to(x.device)]
    if pad_w:
        idx = torch.cat([torch.arange(x.shape[3]), torch.arange(x.shape[3] - 1, x.shape[3] - 1 - pad_w, -1)])
        x = x[..., idx.to(x.device)]
    return x


def dense_image_warp(image, flow):
    """tf.contrib.image.dense_image_warp: out[y,x] = bilinear(image)[y - flow_y, x - flow_x]."""
    b, c, h, w = image.shape
    gy, gx = torch.meshgrid(torch.arange(h, device=image.device, dtype=torch.float32),
                            torch.arange(w, device=image.device, dtype=torch.float32), indexing='ij')
    qy, qx = gy - flow[:, 0], gx - flow[:, 1]

    def prep(q, size):
        floor = torch.clamp(torch.floor(q), 0, size - 2)
        alpha = torch.clamp(q - floor, 0, 1).unsqueeze(1)
        return floor.long(), alpha

    y0, ay = prep(qy, h)
    x0, ax = prep(qx, w)
    flat = image.reshape(b, c, h * w)

    def gather(yy, xx):
        idx = (yy * w + xx).view(b, 1, h * w).expand(b, c, h * w)
        return torch.gather(flat, 2, idx).view(b, c, h, w)

    tl, tr, bl, br = gather(y0, x0), gather(y0, x0 + 1), gather(y0 + 1, x0), gather(y0 + 1, x0 + 1)
    top = ax * (tr - tl) + tl
    bottom = ax * (br - bl) + bl
    return ay * (bottom - top) + top


# ---------------------------------------------------------------- networks


def conv(cin, cout):
    return nn.Conv2d(cin, cout, 3, 1, 1)


class ResBlock(nn.Module):
    def __init__(self, ch=64):
        super().__init__()
        self.conv_1, self.conv_2 = conv(ch, ch), conv(ch, ch)

    def forward(self, x):
        return x + self.conv_2(F.relu(self.conv_1(x)))


class TwoConv(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv_1, self.conv_2 = conv(cin, cout), conv(cout, cout)

    def forward(self, x):
        return F.leaky_relu(self.conv_2(F.leaky_relu(self.conv_1(x), 0.2)), 0.2)


class FNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.ModuleList([TwoConv(6, 32), TwoConv(32, 64), TwoConv(64, 128)])
        self.decoder = nn.ModuleList([TwoConv(128, 256), TwoConv(256, 128), TwoConv(128, 64)])
        self.out1, self.out2 = conv(64, 32), conv(32, 2)

    def forward(self, x):
        for block in self.encoder:
            x = F.max_pool2d(block(x), 2)  # slim.max_pool2d default: 2x2, stride 2, VALID
        for block in self.decoder:
            x = block(x)
            x = resize_bilinear_legacy(x, x.shape[2] * 2, x.shape[3] * 2)
        return torch.tanh(self.out2(F.leaky_relu(self.out1(x), 0.2))) * 24.0


class Generator(nn.Module):
    def __init__(self, num_resblock=16):
        super().__init__()
        self.input_stage = conv(3 + 48, 64)
        self.resblocks = nn.ModuleList([ResBlock(64) for _ in range(num_resblock)])
        # TF conv2d_transpose 'SAME', k3, s2 == PyTorch padding 0 followed by cropping to 2x
        self.conv_tran1 = nn.ConvTranspose2d(64, 64, 3, 2, 0)
        self.conv_tran2 = nn.ConvTranspose2d(64, 64, 3, 2, 0)
        self.output_stage = conv(64, 3)

    def forward(self, x):
        h, w = x.shape[-2:]
        net = F.relu(self.input_stage(x))
        for block in self.resblocks:
            net = block(net)
        net = F.relu(self.conv_tran1(net)[..., :2 * h, :2 * w])
        net = F.relu(self.conv_tran2(net)[..., :4 * h, :4 * w])
        return self.output_stage(net) + bicubic_four(x[:, :3])  # preprocess/deprocess cancel out


class TecoGAN(nn.Module):
    def __init__(self, num_resblock=16):
        super().__init__()
        self.generator = Generator(num_resblock)
        self.fnet = FNet()

    def step(self, cur_lr, state):
        """One recurrent step on (1,3,h,w) RGB [0,1]; returns (output, new_state). state=None for frame 0."""
        b, _, h, w = cur_lr.shape
        if state is None:
            pre_warp = cur_lr.new_zeros(b, 3, 4 * h, 4 * w)
        else:
            pre_lr, pre_gen = state
            flow = self.fnet(torch.cat([pre_lr, cur_lr], dim=1))
            flow = pad_symmetric_end(flow, h - flow.shape[2], w - flow.shape[3])
            flow = resize_bilinear_legacy(flow * 4.0, 4 * h, 4 * w)   # == ops.upscale_four
            pre_warp = dense_image_warp(pre_gen, flow)
        out = self.generator(torch.cat([cur_lr, space_to_depth_tf(pre_warp, 4)], dim=1))
        return out, (cur_lr, out)


# ---------------------------------------------------------------- weights and inference

TF_PREFIX_G = 'generator/generator_unit/'
TF_PREFIX_F = 'fnet/autoencode_unit/'


def tf_name_map(num_resblock=16):
    """PyTorch parameter prefix -> TF variable prefix (weights: '/weights', biases: '/biases')."""
    m = {'generator.input_stage': TF_PREFIX_G + 'input_stage/conv/Conv',
         'generator.output_stage': TF_PREFIX_G + 'output_stage/conv/Conv',
         'generator.conv_tran1': TF_PREFIX_G + 'conv_tran2highres/conv_tran1/Conv2d_transpose',
         'generator.conv_tran2': TF_PREFIX_G + 'conv_tran2highres/conv_tran2/Conv2d_transpose',
         'fnet.out1': TF_PREFIX_F + 'output_stage/conv1/Conv', 'fnet.out2': TF_PREFIX_F + 'output_stage/conv2/Conv'}
    for i in range(num_resblock):
        for j in (1, 2):
            m[f'generator.resblocks.{i}.conv_{j}'] = TF_PREFIX_G + f'resblock_{i + 1}/conv_{j}/Conv'
    for part, prefix in (('encoder', 'encoder'), ('decoder', 'decoder')):
        for i in range(3):
            for j in (1, 2):
                m[f'fnet.{part}.{i}.conv_{j}'] = TF_PREFIX_F + f'{prefix}_{i + 1}/conv_{j}/Conv'
    return m


def load_tecogan(npz_path, device='cpu'):
    """Strictly load TF checkpoint arrays exported by tecogan_verify_tf.py --export (all 100 used)."""
    arrays = dict(np.load(npz_path))
    model = TecoGAN()
    state, used = {}, set()
    for pt, tf_name in tf_name_map().items():
        w, b = arrays[tf_name + '/weights'], arrays[tf_name + '/biases']
        used.update({tf_name + '/weights', tf_name + '/biases'})
        # conv: TF [kh,kw,in,out] -> [out,in,kh,kw]; conv-transpose: TF [kh,kw,out,in] -> [in,out,kh,kw]
        state[pt + '.weight'] = torch.from_numpy(np.ascontiguousarray(w.transpose(3, 2, 0, 1)))
        state[pt + '.bias'] = torch.from_numpy(b)
    unused = set(arrays) - used
    if unused:
        raise ValueError(f'Unused checkpoint arrays: {sorted(unused)[:5]}')
    model.load_state_dict(state, strict=True)
    # Ampere GPUs default to TF32 convolutions (~1e-3 error), which the recurrence would carry from
    # frame to frame; force full FP32 so the port tracks the TF graph (checked by tecogan_check.py).
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    return model.to(device).eval()


def to_rgb_tensor(frame_bgr, device):
    return torch.from_numpy(np.ascontiguousarray(frame_bgr[..., ::-1])).to(device).permute(2, 0, 1)[None].float() / 255.0


def to_uint8_bgr(out):
    """TecoGAN save_img: np.clip(img*255, 0, 255).astype(np.uint8) (truncation), then RGB -> BGR."""
    img = out[0].permute(1, 2, 0).float().cpu().numpy()
    return np.clip(img * 255.0, 0, 255).astype(np.uint8)[..., ::-1].copy()


@torch.inference_mode()
def tecogan_sequence(model, frames_bgr, device, warmup=True):
    """Official inference loop: prepend frames[5:0:-1] as warm-up, yield one output per input frame."""
    n_pad = len(frames_bgr[5:0:-1]) if warmup else 0
    stream = (list(frames_bgr[5:0:-1]) if warmup else []) + list(frames_bgr)
    state = None
    for i, frame in enumerate(stream):
        out, state = model.step(to_rgb_tensor(frame, device), state)
        if i >= n_pad:
            yield to_uint8_bgr(out)
