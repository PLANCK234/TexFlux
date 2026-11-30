"""Matched-degradation controls for the degraded-data LoRA: fine-tune EDVR or Real-ESRGAN on the same clips and degradations.

  --arch edvr   EDVR-L REDS, Charbonnier loss                                        (a regression model that knows the degradation)
  --arch rrdb   RealESRGAN_x4plus + its released discriminator, L1 + VGG19 perceptual + 0.1 GAN (the Real-ESRGAN recipe,
                but with the plain GT as target instead of the USM-sharpened one)    (a non-diffusion generative model that knows it)

Same 15 training clips, same DEGRADE ranges, one draw per training clip, horizontal flip and time reversal as in train_lora.py.
The weights that are saved and tested are the EMA (0.999) of the last step; nothing is selected on test data. ``--infer`` runs a
saved checkpoint on folders of LR frames.
"""
import argparse
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'vsr_reproduction'))
from edvr_arch import EDVR, edvr_sequence, load_edvr  # noqa: E402

from make_degraded_lr import degrade, files_of  # noqa: E402
from realesrgan_run import RRDBNet  # noqa: E402
from redegrade import CORNER  # noqa: E402
from metrics import matlab_resize_matrix  # noqa: E402

EVAL_CLIPS = {'000', '011', '015', '020'}
DEGRADE = {'blur': (0.1, 2.5), 'noise': (0.0, 10.0), 'quality': (40, 95)}  # identical to train_lora.DEGRADE


class UNetDiscriminatorSN(nn.Module):
    """Real-ESRGAN discriminator, key names as in RealESRGAN_x4plus_netD.pth."""

    def __init__(self, nf=64):
        super().__init__()
        sn = nn.utils.spectral_norm
        self.conv0 = nn.Conv2d(3, nf, 3, 1, 1)
        for i, (a, b, down) in enumerate([(1, 2, 1), (2, 4, 1), (4, 8, 1), (8, 4, 0), (4, 2, 0), (2, 1, 0), (1, 1, 0), (1, 1, 0)], 1):
            k, s = (4, 2) if down else (3, 1)
            setattr(self, f'conv{i}', sn(nn.Conv2d(a * nf, b * nf, k, s, 1, bias=False)))
        self.conv9 = nn.Conv2d(nf, 1, 3, 1, 1)

    def forward(self, x):
        act = lambda y: F.leaky_relu(y, 0.2)  # noqa: E731
        up = lambda y: F.interpolate(y, scale_factor=2, mode='bilinear', align_corners=False)  # noqa: E731
        x0 = act(self.conv0(x))
        x1 = act(self.conv1(x0))
        x2 = act(self.conv2(x1))
        x3 = up(act(self.conv3(x2)))
        x4 = up(act(self.conv4(x3)) + x2)
        x5 = up(act(self.conv5(x4)) + x1)
        x6 = act(self.conv6(x5)) + x0
        return self.conv9(act(self.conv8(act(self.conv7(x6)))))


class VGGLoss(nn.Module):
    """L1 on VGG19 features before ReLU, Real-ESRGAN layer weights."""
    LAYERS = {2: 0.1, 7: 0.1, 16: 1.0, 25: 1.0, 34: 1.0}  # conv1_2, conv2_2, conv3_4, conv4_4, conv5_4

    def __init__(self, weights):
        super().__init__()
        import torchvision
        net = torchvision.models.vgg19()
        net.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
        self.features = net.features[:35].eval().requires_grad_(False)
        for m in self.features:
            if isinstance(m, nn.ReLU):
                m.inplace = False
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def extract(self, x):
        x, out = (x - self.mean) / self.std, {}
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i in self.LAYERS:
                out[i] = x
        return out

    def forward(self, x, y):
        fx = self.extract(x)
        with torch.no_grad():
            fy = self.extract(y)
        return sum(w * F.l1_loss(fx[i].float(), fy[i].float()) for i, w in self.LAYERS.items())


_MATS = {}


def resample_gpu(rest):
    """redegrade.CORNER on a batch of restorations (B, 3, H, W RGB in [0, 1]): round to uint8 as a saved PNG would be, MATLAB
    bicubic x1/4 on the GPU (the 0.1 px Gaussian of the corner is an identity in cv2: its 3-tap weights are 1, e^-50, e^-50),
    no noise, JPEG 95 on the CPU. Matches redegrade.py up to float summation order (checked in the README)."""
    blur, noise, quality = CORNER
    if blur > 0.2 or noise:
        raise ValueError(CORNER)
    x = (rest.clamp(0, 1) * 255).round()
    h, w = x.shape[-2:]
    for n in (h, w):
        if n not in _MATS:
            _MATS[n] = torch.from_numpy(matlab_resize_matrix(n, n // 4, 0.25).astype(np.float32)).to(x.device)
    x = torch.einsum('ih,bchw,jw->bcij', _MATS[h], x, _MATS[w]).round().clamp(0, 255).byte()
    out = []
    for img in x.permute(0, 2, 3, 1).cpu().numpy():  # RGB
        ok, code = cv2.imencode('.jpg', np.ascontiguousarray(img[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise OSError('JPEG encoding failed')
        out.append(cv2.imdecode(code, cv2.IMREAD_COLOR)[..., ::-1])
    return torch.from_numpy(np.stack(out).copy()).permute(0, 3, 1, 2).to(rest.device).float() / 255


class Data:
    """Training clips decoded once into a uint8 memmap; batches are made by worker threads."""

    def __init__(self, root, clips, cache, frames, crop, batch, seed):
        self.index = [(c, files_of(root / c)) for c in clips]
        n = [len(f) for _, f in self.index]
        shape = (sum(n), *cv2.imread(str(self.index[0][1][0])).shape)
        self.starts = np.cumsum([0] + n)
        if not cache.exists():
            tmp = cache.with_suffix('.tmp.npy')
            mm = np.lib.format.open_memmap(tmp, mode='w+', dtype=np.uint8, shape=shape)
            files = [f for _, fs in self.index for f in fs]
            with ThreadPoolExecutor(8) as ex:
                for i, img in enumerate(ex.map(lambda f: cv2.imread(str(f)), files)):
                    mm[i] = img
            mm.flush()
            del mm
            tmp.rename(cache)
        self.data = np.load(cache, mmap_mode='r')
        if self.data.shape != shape:
            raise ValueError(f'{cache}: {self.data.shape}, expected {shape}')
        self.frames, self.crop, self.batch, self.seed = frames, crop, batch, seed

    def sample(self, seed):
        rng = random.Random(seed)
        k = rng.randrange(len(self.index))
        first, last = self.starts[k], self.starts[k + 1]
        start = first + rng.randrange(last - first - self.frames + 1)
        h, w = self.data.shape[1:3]
        y, x = 4 * rng.randrange((h - self.crop) // 4 + 1), 4 * rng.randrange((w - self.crop) // 4 + 1)
        level = (rng.uniform(*DEGRADE['blur']), rng.uniform(*DEGRADE['noise']), rng.randint(*DEGRADE['quality']))
        noise = np.random.default_rng(rng.randrange(2 ** 32))
        gt = [np.array(self.data[i, y:y + self.crop, x:x + self.crop]) for i in range(start, start + self.frames)]
        lr = [degrade(g, level, noise) for g in gt]
        if rng.random() < 0.5:
            gt, lr = [g[:, ::-1] for g in gt], [v[:, ::-1] for v in lr]
        if rng.random() < 0.5:
            gt, lr = gt[::-1], lr[::-1]
        t = lambda v: torch.from_numpy(np.stack(v)[..., ::-1].copy()).permute(0, 3, 1, 2)  # noqa: E731
        return t(lr), t(gt[self.frames // 2][None])

    def batches(self, steps, workers=8, ahead=24):
        ids = [self.seed * 10 ** 7 + i for i in range(steps * self.batch)]
        with ThreadPoolExecutor(workers) as ex:
            pending = [ex.submit(self.sample, s) for s in ids[:ahead]]
            for step in range(steps):
                items = []
                for _ in range(self.batch):
                    items.append(pending.pop(0).result())
                    nxt = step * self.batch + len(items) - 1 + ahead
                    if nxt < len(ids):
                        pending.append(ex.submit(self.sample, ids[nxt]))
                yield torch.stack([a for a, _ in items]), torch.cat([b for _, b in items])


def train(args):
    if EVAL_CLIPS & set(args.clips):
        raise SystemExit('REDS4 clips are evaluation clips')
    if args.out.exists():
        raise SystemExit(f'{args.out} exists')
    torch.manual_seed(args.seed)
    dev = args.device
    if args.arch == 'edvr':
        net, config = load_edvr(args.weights, dev)
    else:
        net, config = RRDBNet().to(dev), {}
        net.load_state_dict(torch.load(args.weights, map_location='cpu', weights_only=True)['params_ema'], strict=True)
    net.train()
    ema = {k: v.detach().clone() for k, v in net.state_dict().items()}
    cascade = None
    if args.cascade:  # RDG: the generator is trained on what it sees at test time, a restored clip re-sampled to the LR grid
        if args.arch != 'rrdb':
            raise SystemExit('--cascade is for --arch rrdb')
        ck = torch.load(args.cascade, map_location='cpu', weights_only=True)
        cascade = EDVR(**ck['config']).eval().requires_grad_(False).to(dev)
        cascade.load_state_dict(ck['params_ema'], strict=True)
    window = config['num_frame'] if args.arch == 'edvr' else cascade.num_frame if cascade is not None else 1  # 5 (REDS) or 7 (Vimeo)
    data = Data(args.gt_root, args.clips, args.cache, window, args.crop, args.batch, args.seed)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, betas=(0.9, 0.99))
    scaler = torch.amp.GradScaler('cuda', init_scale=1024)
    if args.arch == 'rrdb':
        disc = UNetDiscriminatorSN().to(dev).train()
        disc.load_state_dict(torch.load(args.disc, map_location='cpu', weights_only=True)['params'], strict=True)
        opt_d = torch.optim.Adam(disc.parameters(), lr=args.lr, betas=(0.9, 0.99))
        scaler_d = torch.amp.GradScaler('cuda', init_scale=1024)
        vgg = VGGLoss(args.vgg).to(dev)
    lr_at = lambda s: args.lr * min(1.0, s / 50) * (0.5 + 0.5 * np.cos(np.pi * s / args.steps) * 0.98 + 0.01)  # noqa: E731
    log, t0 = [], time.time()
    for step, (lr, gt) in enumerate(data.batches(args.steps), 1):
        lr, gt = lr.to(dev).float() / 255, gt.to(dev).float() / 255
        lr_s = None
        if cascade is not None:
            with torch.no_grad():
                rest = cascade(lr)
                lr = resample_gpu(rest)[:, None]
                if args.equi:  # same restoration moved by a sub-LR-pixel shift (1-3 HR px) before re-sampling
                    srng = random.Random(args.seed * 10 ** 7 + step)
                    sy, sx = 0, 0
                    while (sy, sx) == (0, 0):
                        sy, sx = srng.randrange(4), srng.randrange(4)
                    hh, ww = rest.shape[-2:]
                    lr_s = resample_gpu(F.pad(rest, (0, sx, 0, sy), mode='reflect')[..., sy:sy + hh, sx:sx + ww])
        for o in [opt] + ([opt_d] if args.arch == 'rrdb' else []):
            for g in o.param_groups:
                g['lr'] = lr_at(step)
        row = {'step': step}
        with torch.autocast('cuda', dtype=torch.float16):
            sr = net(lr if args.arch == 'edvr' else lr[:, 0])
        sr = sr.float()
        if args.arch == 'edvr':
            loss = torch.sqrt((sr - gt) ** 2 + 1e-12).mean()
            row['pix'] = loss.item()
        else:
            pix = F.l1_loss(sr, gt)
            disc.requires_grad_(False)
            with torch.autocast('cuda', dtype=torch.float16):
                per = vgg(sr, gt)
                fake = disc(sr)
            gan = F.softplus(-fake.float()).mean()
            loss = pix + per + 0.1 * gan
            row.update(pix=pix.item(), per=per.item(), gan=gan.item())
            if lr_s is not None:  # shift equivariance: G(shifted input) must equal the shifted G(input), away from the borders
                with torch.autocast('cuda', dtype=torch.float16):
                    sr_s = net(lr_s).float()
                hh, ww, m = sr.shape[-2], sr.shape[-1], 16
                equi = F.l1_loss(sr_s[..., m:hh - sy - m, m:ww - sx - m], sr[..., sy + m:hh - m, sx + m:ww - m])
                loss = loss + args.equi * equi
                row['equi'] = equi.item()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        row['norm'] = float(nn.utils.clip_grad_norm_(net.parameters(), args.clip))
        scaler.step(opt)
        scaler.update()
        if args.arch == 'rrdb':
            disc.requires_grad_(True)
            opt_d.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.float16):
                real_l = F.softplus(-disc(gt).float()).mean()
                fake_l = F.softplus(disc(sr.detach()).float()).mean()
            scaler_d.scale(real_l + fake_l).backward()
            scaler_d.step(opt_d)
            scaler_d.update()
            row.update(d_real=real_l.item(), d_fake=fake_l.item())
        with torch.no_grad():
            for k, v in net.state_dict().items():
                ema[k].lerp_(v, 0.001) if v.is_floating_point() else ema[k].copy_(v)
        log.append(row)
        if step % 100 == 0 or step == args.steps:
            recent = log[-100:]
            print(f'[{time.time() - t0:6.0f}s] {step} ' + ' '.join(f'{k} {np.nanmean([r[k] for r in recent]):.4f}' for k in row if k != 'step')
                  + f' peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB', flush=True)
    meta = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items() if k in (
        'arch', 'clips', 'steps', 'batch', 'crop', 'lr', 'clip', 'seed', 'cascade', 'equi')}
    meta.update(degrade=DEGRADE, seconds=time.time() - t0, peak_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
    if not all(torch.isfinite(v).all() for v in ema.values()):
        raise SystemExit('non-finite weights')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'arch': args.arch, 'config': config, 'params_ema': {k: v.cpu() for k, v in ema.items()}, 'meta': meta}, args.out)
    args.out.with_suffix('.log.json').write_text(json.dumps({'meta': meta, 'log': log}) + '\n', encoding='utf-8')


@torch.inference_mode()
def infer(args):
    ck = torch.load(args.infer, map_location='cpu', weights_only=True)
    net = (EDVR(**ck['config']) if ck['arch'] == 'edvr' else RRDBNet()).eval().to(args.device)
    net.load_state_dict(ck['params_ema'], strict=True)
    for clip in args.clips:
        out = args.out / clip
        out.mkdir(parents=True, exist_ok=False)
        frames = [cv2.imread(str(f), cv2.IMREAD_COLOR) for f in files_of(args.lr_root / clip)[:args.max_frames]]
        if ck['arch'] == 'edvr':
            results = edvr_sequence(net, frames, args.device)
        else:
            def rrdb():
                for f in frames:
                    x = torch.from_numpy(f[..., ::-1].copy()).to(args.device).permute(2, 0, 1)[None] / 255
                    y = (net(x)[0].clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
                    yield y[..., ::-1]
            results = rrdb()
        for i, y in enumerate(results, 1):
            cv2.imwrite(str(out / f'{i:06d}.png'), y)
        print(clip, i, 'frames', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--arch', choices=['edvr', 'rrdb'])
    p.add_argument('--gt-root', type=Path)
    p.add_argument('--clips', nargs='+', required=True)
    p.add_argument('--weights', type=Path)
    p.add_argument('--disc', type=Path)
    p.add_argument('--vgg', type=Path)
    p.add_argument('--cache', type=Path, help='uint8 .npy cache of the training frames (about 4 GB)')
    p.add_argument('--steps', type=int, default=3000)
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--crop', type=int, default=256, help='HR crop, multiple of 16')
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--clip', type=float, default=10.0, help='gradient norm clipping')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--cascade', type=Path, help='fine-tuned EDVR checkpoint: train the rrdb generator on its restorations, re-sampled '
                   'with redegrade.CORNER (restore -> re-sample -> generate)')
    p.add_argument('--equi', type=float, default=0.0, help='with --cascade: weight of the sub-pixel shift-equivariance loss (RDG-E); '
                   '0 = off, identical to the runs before it was added')
    p.add_argument('--infer', type=Path, help='fine-tuned checkpoint: run it on --lr-root instead of training')
    p.add_argument('--lr-root', type=Path)
    p.add_argument('--max-frames', type=int)
    p.add_argument('--device', default='cuda')
    p.add_argument('--out', type=Path, required=True, help='checkpoint to write, or output folder with --infer')
    args = p.parse_args()
    infer(args) if args.infer else train(args)


if __name__ == '__main__':
    main()
