"""Fine-tune a temporal LoRA of STAR on paired REDS clips (small-scale, single shared GPU).

x0 = VAE(HR crop), hint = VAE(condition crop), x_t = alpha x0 + sigma eps, the network predicts v = alpha eps - sigma x0.
  loss = |v_hat - v|^2 + lambda_t * (1 - t/T) * |(x0_hat[f+1]-x0_hat[f]) - (x0[f+1]-x0[f])|^2
The second term asks the predicted clean latents to change over time exactly as the ground truth does (neither flicker nor
freeze); like STAR's frequency loss it is down-weighted at high noise, where x0_hat is uninformative.
Never include evaluation clips in --clips. With --degrade the LR frames are made online from the HR crop with random blur, noise and JPEG
(one draw per training clip, ranges DEGRADE) instead of reading the clean bicubic LR.
"""
import argparse
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from make_degraded_lr import degrade
from lora import inject, lora_parameters, save_lora
from star_lib import EXTS, Star, bgr_to_video


DEGRADE = {'blur': (0.1, 2.5), 'noise': (0.0, 10.0), 'quality': (40, 95)}  # uniform; covers, but does not single out, the test levels


def sample_clip(rng, args, clips):
    clip = rng.choice(clips)
    files = sorted(f for f in (args.gt_root / clip).iterdir() if f.suffix.lower() in EXTS)
    lr_files = sorted(f for f in (args.lr_root / clip).iterdir() if f.suffix.lower() in EXTS)
    start = rng.randrange(len(files) - args.frames + 1)
    ch, cw = args.crop_h, args.crop_w
    flip, rev = rng.random() < 0.5, rng.random() < 0.5
    y = x = None
    gt, lr = [], []
    if args.degrade:
        level = (rng.uniform(*DEGRADE['blur']), rng.uniform(*DEGRADE['noise']), rng.randint(*DEGRADE['quality']))
        noise_rng = np.random.default_rng(rng.randrange(2 ** 32))
    for i in range(start, start + args.frames):
        g, l = cv2.imread(str(files[i])), cv2.imread(str(lr_files[i]))
        if y is None:
            y, x = rng.randrange(l.shape[0] - ch // 4 + 1), rng.randrange(l.shape[1] - cw // 4 + 1)
        gt.append(g[4 * y:4 * y + ch, 4 * x:4 * x + cw])
        lr.append(degrade(gt[-1], level, noise_rng) if args.degrade else l[y:y + ch // 4, x:x + cw // 4])
    if rev:
        gt, lr = gt[::-1], lr[::-1]
    gt, lr = bgr_to_video(gt), bgr_to_video(lr)
    if flip:
        gt, lr = gt.flip(-1), lr.flip(-1)
    return gt, F.interpolate(lr, (ch, cw), mode='bilinear')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gt-root', type=Path, required=True)
    p.add_argument('--lr-root', type=Path, required=True)
    p.add_argument('--clips', nargs='+', required=True)
    p.add_argument('--weights', required=True)
    p.add_argument('--vae-dir', required=True)
    p.add_argument('--embeds', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--rank', type=int, default=16)
    p.add_argument('--parts', nargs='+', default=['unet'], choices=['unet', 'control'])
    p.add_argument('--steps', type=int, default=600)
    p.add_argument('--frames', type=int, default=12)
    p.add_argument('--crop-h', type=int, default=464, help='must be 64n-48 (STAR network constraint)')
    p.add_argument('--crop-w', type=int, default=512, help='must be a multiple of 64')
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--lambda-temporal', type=float, default=1.0)
    p.add_argument('--t-max', type=int, default=900)
    p.add_argument('--prompt-drop', type=float, default=0.1, help='Probability of the empty prompt')
    p.add_argument('--degrade', action='store_true', help='Train on randomly degraded LR instead of clean bicubic LR')
    p.add_argument('--save-every', type=int, default=100)
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    if {'000', '011', '015', '020'} & set(args.clips):
        p.error('REDS4 clips are evaluation clips')
    if (args.crop_h + 48) % 64 or args.crop_w % 64:
        p.error('crop must be (64n-48) x 64m')
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    star = Star(args.weights, args.vae_dir, args.embeds)
    unet, diffusion = star.unet, star.diffusion
    n = inject(unet, args.rank, 1.0, tuple(args.parts))
    params = list(lora_parameters(unet).values())
    for q in params:
        q.requires_grad_(True)
    print(f'{n} LoRA layers, {sum(q.numel() for q in params) / 1e6:.2f} M trainable parameters', flush=True)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler('cuda', init_scale=1024)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    meta = {'rank': args.rank, 'parts': list(args.parts), 'clips': args.clips, 'steps': args.steps, 'frames': args.frames,
            'crop': [args.crop_h, args.crop_w], 'lr': args.lr, 'lambda_temporal': args.lambda_temporal,
            'degrade': DEGRADE if args.degrade else None, 'seed': args.seed}
    log, t0 = [], time.time()
    for step in range(1, args.steps + 1):
        gt, cond = sample_clip(rng, args, args.clips)
        x0, hint = star.encode(gt), star.encode(cond)
        t = torch.LongTensor([rng.randrange(args.t_max)]).to('cuda')
        sigma = float(diffusion.sigmas[t.item()])
        alpha = float(diffusion.alphas[t.item()])
        eps = torch.randn_like(x0)
        xt = alpha * x0 + sigma * eps
        v = alpha * eps - sigma * x0
        y = star.embeds['empty' if rng.random() < args.prompt_drop else 'positive']
        for group in opt.param_groups:
            group['lr'] = args.lr * min(1.0, step / 50)
        with torch.autocast('cuda', dtype=torch.float16):
            pred = unet(xt, t, y, hint=hint)
        pred = pred.float()
        loss_v = F.mse_loss(pred, v)
        x0_hat = alpha * xt - sigma * pred
        loss_t = F.mse_loss(x0_hat[:, :, 1:] - x0_hat[:, :, :-1], x0[:, :, 1:] - x0[:, :, :-1])
        loss = loss_v + args.lambda_temporal * (1 - t.item() / 1000) * loss_t
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        log.append({'step': step, 't': t.item(), 'loss_v': loss_v.item(), 'loss_t': loss_t.item(),
                    'grad_norm': float(norm) if np.isfinite(float(norm)) else None})
        if step % 10 == 0:
            recent = log[-10:]
            print(f'[{time.time() - t0:6.0f}s] {step} loss_v {np.mean([r["loss_v"] for r in recent]):.4f} loss_t '
                  f'{np.mean([r["loss_t"] for r in recent]):.4f} norm {norm:.3f} '
                  f'peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB', flush=True)
        if step % args.save_every == 0 or step == args.steps:
            save_lora(unet, args.out, {**meta, 'step': step})
            args.out.with_suffix('.log.json').write_text(json.dumps({'meta': meta, 'log': log}) + '\n')


if __name__ == '__main__':
    main()
