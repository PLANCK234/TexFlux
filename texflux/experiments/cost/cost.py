"""Inference cost: wall time, peak GPU memory and FLOPs of the propagation transports and of the networks in our pipeline.

Transports, per frame, (a) CPU / OpenCV as used in all our experiments, (b) GPU / torch grid_sample (like-for-like with
DGAF-VSR, which warps on the GPU): bilinear plain (L), BFECC + limiter (B), DGAF-VSR's OGWM as released (nearest x4 ->
grid_sample on the full 4x grid -> nearest x1/4), and our equivalent OGWM that samples only the needed positions.
Also DIS flow (both directions) + occlusion check, which every flow-guided variant needs.
Networks (GPU): EDVR-V restorer (7-frame window), RRDB generator (RDG), official Real-ESRGAN; FLOPs by
torch.utils.flop_counter (one forward), time = median of N runs after warm-up, peak memory = max_memory_allocated.
usage: cost.py OUT_JSON CKPT_DIR RESRGAN_PTH
"""
import json
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'eptp')); sys.path.insert(0, str(R.parent / 'generative_vsr')); sys.path.insert(0, str(R.parent / 'vsr_reproduction'))
import eptp  # noqa: E402
import transports_ext  # noqa: E402
from analyze_edvr import occlusion_mask  # noqa: E402
from edvr_arch import EDVR  # noqa: E402
from realesrgan_run import RRDBNet  # noqa: E402

DEV = 'cuda'
SIZES = {'640x336': (336, 640), '1280x720': (720, 1280)}


def timeit(fn, n=10, warm=2, gpu=False):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(n):
        if gpu:
            torch.cuda.synchronize()
        t = time.perf_counter(); fn()
        if gpu:
            torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts) * 1000  # ms


def grid(flow):  # flow (1, H, W, 2) pixels -> normalised grid, align_corners=True (correct coordinates)
    _, h, w, _ = flow.shape
    gy, gx = torch.meshgrid(torch.arange(h, device=flow.device), torch.arange(w, device=flow.device), indexing='ij')
    x = (gx + flow[..., 0]) * 2 / (w - 1) - 1; y = (gy + flow[..., 1]) * 2 / (h - 1) - 1
    return torch.stack((x, y), -1)


def g_lin(s, bw, fw):
    return F.grid_sample(s, grid(bw), 'bilinear', 'reflection', True)


def g_bfecc(s, bw, fw):
    fwd = g_lin(s, bw, fw); back = F.grid_sample(fwd, grid(fw), 'bilinear', 'reflection', True)
    out = g_lin(s + 0.5 * (s - back), bw, fw)
    lo = F.grid_sample(-F.max_pool2d(-s, 3, 1, 1), grid(bw), 'nearest', 'reflection', True)
    hi = F.grid_sample(F.max_pool2d(s, 3, 1, 1), grid(bw), 'nearest', 'reflection', True)
    return torch.minimum(torch.maximum(out, lo), hi)


def g_ogwm_released(s, bw4):
    """as pipeline_DGAFFeaAlign.py:925-930 (flow given at 4x resolution, as RAFT computes it there)"""
    u = F.interpolate(s, scale_factor=4, mode='nearest')
    return F.interpolate(F.grid_sample(u, grid(bw4), 'bilinear', 'zeros', True), scale_factor=0.25, mode='nearest')


def transports(out):
    rng = np.random.default_rng(0)
    for sz, (h, w) in SIZES.items():
        x0 = rng.integers(0, 256, (h, w, 3), dtype=np.uint8); x1 = np.roll(x0, (1, 2), (0, 1))
        bw = eptp.flow(x1, x0); fw = eptp.flow(x0, x1); s = x0.astype(np.float32)
        r = {'cpu_ms': {}, 'gpu_ms': {}, 'gpu_peak_MiB': {}}
        r['cpu_ms']['DIS flow x2 + occlusion'] = timeit(lambda: (eptp.flow(x1, x0), eptp.flow(x0, x1), occlusion_mask(bw, fw)), n=5)
        for name, (interp, scheme) in {'L': ('lin', 'plain'), 'C': ('cub', 'plain'), 'LZ': ('lz', 'plain'), 'B': ('lin', 'bfecc'),
                                       'BC': ('cub', 'bfecc')}.items():
            r['cpu_ms'][name] = timeit(lambda: eptp.transport(s, bw, fw, interp, scheme, True))
        r['cpu_ms']['OGWM (sampled, ours)'] = timeit(lambda: transports_ext.ogwm(s, bw, True))
        r['cpu_ms']['blend (1-a)x + a T(s)'] = timeit(lambda: 0.4 * s + 0.6 * s)
        st = torch.from_numpy(s).permute(2, 0, 1)[None].to(DEV)
        bwt, fwt = torch.from_numpy(bw)[None].to(DEV), torch.from_numpy(fw)[None].to(DEV)
        bw4 = F.interpolate(bwt.permute(0, 3, 1, 2), scale_factor=4, mode='bilinear').permute(0, 2, 3, 1) * 4
        for name, fn in {'L': lambda: g_lin(st, bwt, fwt), 'B': lambda: g_bfecc(st, bwt, fwt),
                         'OGWM (as released, full 4x grid)': lambda: g_ogwm_released(st, bw4)}.items():
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
            r['gpu_ms'][name] = timeit(fn, n=20, gpu=True)
            r['gpu_peak_MiB'][name] = (torch.cuda.max_memory_allocated() - base) / 2 ** 20
        out[sz] = r
        print(sz, json.dumps(r), flush=True)


def nets(out, ckdir, resrgan):
    def load(p):
        ck = torch.load(p, map_location='cpu', weights_only=True)
        net = (EDVR(**ck['config']) if ck['arch'] == 'edvr' else RRDBNet()).eval().to(DEV)
        net.load_state_dict(ck['params_ema'], strict=True); return net
    official = RRDBNet().eval().to(DEV)
    official.load_state_dict(torch.load(resrgan, map_location='cpu', weights_only=True)['params_ema'], strict=True)
    models = {'EDVR-V restorer (7 LR frames -> 1 HR)': (load(Path(ckdir) / 'ft_edvr_v.pt'), 'edvr'),
              'RRDB generator (RDG, on re-degraded LR)': (load(Path(ckdir) / 'ft_rdgv_s0.pt'), 'sr'),
              'Real-ESRGAN x4plus (official)': (official, 'sr')}
    for sz, (h, w) in SIZES.items():
        lh, lw = h // 4, w // 4
        r = {}
        for name, (net, kind) in models.items():
            x = torch.rand((1, net.num_frame, 3, lh, lw) if kind == 'edvr' else (1, 3, lh, lw), device=DEV)
            with torch.inference_mode():
                with FlopCounterMode(display=False) as fc:
                    net(x)
                torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                try:
                    ms = timeit(lambda: net(x), n=5, gpu=True); peak = torch.cuda.max_memory_allocated() / 2 ** 30
                except torch.OutOfMemoryError:
                    ms, peak = None, 'OOM'
            r[name] = {'GFLOPs': fc.get_total_flops() / 1e9, 'ms': ms, 'peak_GiB': peak,
                       'params_M': sum(p.numel() for p in net.parameters()) / 1e6}
        out[sz] = r
        print(sz, json.dumps(r), flush=True)


def main():
    out = {'gpu': torch.cuda.get_device_name(0), 'cpu_threads': cv2.getNumThreads(), 'transports': {}, 'networks': {}}
    transports(out['transports'])
    nets(out['networks'], sys.argv[2], sys.argv[3])
    Path(sys.argv[1]).parent.mkdir(parents=True, exist_ok=True)
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
