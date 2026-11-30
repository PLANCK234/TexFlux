"""Evaluation with metrics independent of the propagation's own flow estimator (review item 4.1), dense a-sweep (4.2) and the
extra baselines of eptp/transports_more.py (4.6). Post hoc, on already-used validation-6 inputs.

Per frame, same protocol as stream_eval.py / eval_frames.py for PSNR (baselines), LPIPS, tLPIPS, tOF and the DIS-GT-flow warp error,
plus:
  DISTS               Ding et al. 2020 (DISTS_pytorch, VGG16 backbone)
  warp_raft           warp error with RAFT-large flow estimated on the ground truth (independent of DIS, which the
                      propagation uses on its inputs), forward-backward occlusion check as for the DIS version
  e_temporal          mean |(s_t - W s_{t-1}) - (g_t - W g_{t-1})| over valid pixels, W = RAFT-GT backward warp: penalises
                      both added flicker and removed true motion-compensated change (blurring cannot win it)
  rho4.0              correlation of the output's sigma-4 high band with the ground truth's (texture truthfulness)
usage: indep_eval.py --gt-root GT --in-root IN --clips ... --configs NAME:a,interp,scheme,limiter,cap ... --out OUT.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'eptp')); sys.path.insert(0, str(R / 'experiments' / 'benchmark'))
sys.path.insert(0, str(R.parent / 'generative_vsr')); sys.path.insert(0, str(R.parent / 'vsr_reproduction'))
import transports_more  # noqa: E402

transports_more.install()
from eptp import flow, propagate  # noqa: E402
from benchmark import Perceptual, TemporalExtra, mean, read_dir  # noqa: E402
from metrics import GPUMetrics, null_inf  # noqa: E402
from stream_eval import texture  # noqa: E402
from sweep import parse  # noqa: E402
from analyze_edvr import occlusion_mask, warp  # noqa: E402

KEYS = ('psnr', 'lpips', 'dists', 'tlp100', 'tof', 'warp_dis', 'warp_raft', 'e_temporal', 'rho4.0')


class Raft:
    def __init__(self, dev):
        from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
        self.net = raft_large(weights=Raft_Large_Weights.DEFAULT).eval().to(dev); self.dev = dev

    def __call__(self, a, b):  # flow from a to b, BGR uint8 -> HxWx2 float32
        t = lambda x: torch.from_numpy(x[..., ::-1].copy()).permute(2, 0, 1)[None].float().to(self.dev) / 127.5 - 1  # noqa: E731
        with torch.inference_mode():
            return self.net(t(a), t(b))[-1][0].permute(1, 2, 0).cpu().numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--gt-root', type=Path, required=True); p.add_argument('--in-root', type=Path, required=True)
    p.add_argument('--clips', nargs='+', required=True); p.add_argument('--configs', nargs='+', required=True)
    p.add_argument('--crop', type=int, default=4); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    import DISTS_pytorch
    from DISTS_pytorch import DISTS
    dev = a.device
    dists = DISTS(load_weights=False)  # the package looks for weights.pt under sys.prefix; load its bundled file instead
    w = torch.load(Path(DISTS_pytorch.__file__).parent / 'weights.pt', map_location='cpu', weights_only=True)
    dists.alpha.data, dists.beta.data = w['alpha'], w['beta']
    dists = dists.to(dev).eval()
    metric, perceptual, extra, raft = GPUMetrics(dev), Perceptual(dev, a.crop, []), TemporalExtra(a.crop), Raft(dev)
    confs = dict(parse(c) for c in a.configs)
    names = ['in'] + list(confs)
    res = {n: {'per_clip': {}} for n in names}
    c0 = a.crop
    t0 = time.time()
    for clip in a.clips:
        gt = read_dir(a.gt_root / clip); x = read_dir(a.in_root / clip)
        gt_gpu = [torch.from_numpy(g).to(dev) for g in gt]
        gt_bytes = [perceptual.byte(g) for g in gt_gpu]
        gt_change = [None] + [perceptual.distance(perceptual.to_float(gt_bytes[i - 1]), perceptual.to_float(gt_bytes[i])) for i in range(1, len(gt))]
        gt_dis = [None] + [extra.gt_pair(gt[i - 1], gt[i]) for i in range(1, len(gt))]
        gt_raft, gt_res = [None], [None]
        for i in range(1, len(gt)):
            ga, gb = gt[i - 1][c0:-c0, c0:-c0], gt[i][c0:-c0, c0:-c0]
            fbw, ffw = raft(gb, ga), raft(ga, gb)
            valid = ~occlusion_mask(fbw, ffw)
            gt_raft.append((fbw, valid)); gt_res.append(gb.astype(np.float32) - warp(ga, fbw).astype(np.float32))
        gt_t = [torch.from_numpy(g[..., ::-1].copy()).permute(2, 0, 1)[None].float().to(dev) / 255 for g in gt]
        flows = [None] + [(flow(x[t], x[t - 1]), flow(x[t - 1], x[t])) for t in range(1, len(x))]
        for name in names:
            gen = iter(x) if name == 'in' else (np.clip(np.rint(y), 0, 255).astype(np.uint8) for y in propagate(x, flows=flows, **confs[name]))
            rows = {k: [] for k in KEYS}
            prev, prev_np = None, None
            for i, sr in enumerate(gen):
                sr_gpu = torch.from_numpy(sr).to(dev)
                rows['psnr'].append(null_inf(metric.all_protocols(sr_gpu, gt_gpu[i], a.crop)['part1'][0]))
                cur = perceptual.to_float(perceptual.byte(sr_gpu))
                rows['lpips'].append(perceptual.distance(perceptual.to_float(gt_bytes[i]), cur))
                st = torch.from_numpy(sr[..., ::-1].copy()).permute(2, 0, 1)[None].float().to(dev) / 255
                with torch.inference_mode():
                    rows['dists'].append(float(dists(gt_t[i], st, batch_average=True)))
                rows['rho4.0'].append(texture(sr, gt[i], a.crop)['rho4.0'])
                if prev is not None:
                    rows['tlp100'].append(abs(perceptual.distance(prev, cur) - gt_change[i]) * 100)
                    tof, err = extra.scores(prev_np, sr, gt_dis[i]); rows['tof'].append(tof); rows['warp_dis'].append(err)
                    fbw, valid = gt_raft[i]
                    sa, sb = prev_np[c0:-c0, c0:-c0], sr[c0:-c0, c0:-c0]
                    d_sr = sb.astype(np.float32) - warp(sa, fbw).astype(np.float32)
                    rows['warp_raft'].append(float(np.abs(d_sr).mean(-1)[valid].mean()))
                    rows['e_temporal'].append(float(np.abs(d_sr - gt_res[i]).mean(-1)[valid].mean()))
                prev, prev_np = cur, sr
            res[name]['per_clip'][clip] = {k: mean(v) for k, v in rows.items()}
        print(f'[{time.time() - t0:6.0f}s] {clip} {len(names)} methods', flush=True)
    for n in names:
        cl = res[n]['per_clip']
        res[n]['mean_over_clips'] = {k: mean([c[k] for c in cl.values()]) for k in KEYS}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({'in_root': str(a.in_root), 'clips': a.clips, 'configs': a.configs, 'methods': res}, indent=1))


if __name__ == '__main__':
    main()
