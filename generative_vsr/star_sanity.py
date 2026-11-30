"""Sanity checks of the STAR port: VAE round trip (accuracy ceiling) and one-step x0 prediction from real latents."""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from star_lib import Star, bgr_to_video, read_dir, video_to_bgr


def psnr(a, b):
    return float(np.mean([10 * np.log10(255 ** 2 / np.mean((x.astype(float) - y) ** 2)) for x, y in zip(a, b)]))


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gt', type=Path, required=True)
    p.add_argument('--lr', type=Path, required=True)
    p.add_argument('--edvr', type=Path, required=True)
    p.add_argument('--weights', required=True)
    p.add_argument('--vae-dir', required=True)
    p.add_argument('--embeds', required=True)
    p.add_argument('--frames', type=int, default=8)
    a = p.parse_args()
    star = Star(a.weights, a.vae_dir, a.embeds)
    gt, lr, edvr = (read_dir(d)[:a.frames] for d in (a.gt, a.lr, a.edvr))
    vid = bgr_to_video(gt)
    bil = F.interpolate(bgr_to_video(lr), vid.shape[2:], mode='bilinear')
    z_gt, z_edvr, z_bil = (star.encode(v) for v in (vid, bgr_to_video(edvr), bil))
    rt_gt, rt_edvr, rt_bil = (video_to_bgr(star.decode(z)) for z in (z_gt, z_edvr, z_bil))
    print(f'VAE round trip vs input: GT {psnr(rt_gt, gt):.2f}  EDVR {psnr(rt_edvr, edvr):.2f}  bilinear {psnr(rt_bil, video_to_bgr(bil)):.2f}')
    print(f'vs GT: GT-roundtrip {psnr(rt_gt, gt):.2f}, EDVR {psnr(edvr, gt):.2f}, EDVR round trip {psnr(rt_edvr, gt):.2f}, bilinear round trip {psnr(rt_bil, gt):.2f}')
    print('latent std', *(f'{z.std().item():.3f}' for z in (z_gt, z_edvr, z_bil)))
    for name, hint in (('bilinear hint', z_bil), ('EDVR hint', z_edvr), ('GT hint', z_gt)):
        for t in (20, 100, 250, 500, 899):
            torch.manual_seed(0)
            tt = torch.LongTensor([t]).to('cuda')
            xt = star.diffusion.diffuse(z_gt, tt)
            with torch.autocast('cuda', dtype=torch.float16):
                v = star.unet(xt, tt, star.embeds['positive'], hint=hint).float()
            al, si = star.diffusion.alphas[t].item(), star.diffusion.sigmas[t].item()
            x0 = al * xt - si * v
            err, base = F.mse_loss(x0, z_gt).item(), F.mse_loss(xt / al, z_gt).item()
            print(f'{name:14s} t={t:4d} alpha {al:.3f} sigma {si:.3f}: x0 latent MSE {err:.4f} (noisy input {base:.3f}, '
                  f'hint itself {F.mse_loss(hint, z_gt).item():.4f})', flush=True)


if __name__ == '__main__':
    main()
