"""Same-hardware cost (RTX A6000): GPU transports (bilinear, limited BFECC, OGWM as released) and the networks, 1280x720 output."""
import json, statistics, sys, time
import torch, torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode
sys.path.insert(0, '.')
from realesrgan_run import RRDBNet
from edvr_arch import EDVR
dev = 'cuda'

def timeit(fn, n=20, warm=3):
    for _ in range(warm): fn()
    ts = []
    for _ in range(n):
        torch.cuda.synchronize(); t = time.perf_counter(); fn(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    return statistics.median(ts) * 1000

def grid(flow):
    _, h, w, _ = flow.shape
    gy, gx = torch.meshgrid(torch.arange(h, device=flow.device), torch.arange(w, device=flow.device), indexing='ij')
    return torch.stack(((gx + flow[..., 0]) * 2 / (w - 1) - 1, (gy + flow[..., 1]) * 2 / (h - 1) - 1), -1)

def g_lin(s, bw): return F.grid_sample(s, grid(bw), 'bilinear', 'reflection', True)
def g_bfecc(s, bw, fw):
    fwd = g_lin(s, bw); back = F.grid_sample(fwd, grid(fw), 'bilinear', 'reflection', True); out = g_lin(s + 0.5 * (s - back), bw)
    lo = F.grid_sample(-F.max_pool2d(-s, 3, 1, 1), grid(bw), 'nearest', 'reflection', True)
    hi = F.grid_sample(F.max_pool2d(s, 3, 1, 1), grid(bw), 'nearest', 'reflection', True)
    return torch.minimum(torch.maximum(out, lo), hi)
def g_ogwm(s, bw4):
    u = F.interpolate(s, scale_factor=4, mode='nearest')
    return F.interpolate(F.grid_sample(u, grid(bw4), 'bilinear', 'zeros', True), scale_factor=0.25, mode='nearest')

out = {'gpu': torch.cuda.get_device_name(0), 'transports_720p': {}, 'networks_720p': {}}
h, w = 720, 1280
s = torch.rand(1, 3, h, w, device=dev) * 255; bw = (torch.rand(1, h, w, 2, device=dev) - 0.5) * 4; fw = -bw
bw4 = F.interpolate(bw.permute(0, 3, 1, 2), scale_factor=4, mode='bilinear').permute(0, 2, 3, 1) * 4
for name, fn in (('bilinear', lambda: g_lin(s, bw)), ('limited BFECC', lambda: g_bfecc(s, bw, fw)), ('OGWM (released, 4x grid)', lambda: g_ogwm(s, bw4))):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
    ms = timeit(fn); out['transports_720p'][name] = {'ms': ms, 'peak_MiB': (torch.cuda.max_memory_allocated() - base) / 2 ** 20}
official = RRDBNet().eval().to(dev); official.load_state_dict(torch.load(sys.argv[1], map_location='cpu', weights_only=True)['params_ema'], strict=True)
ck = torch.load(sys.argv[2], map_location='cpu', weights_only=True); edvr = EDVR(**ck['config']).eval().to(dev); edvr.load_state_dict(ck['params_ema'], strict=True)
for name, net, x in (('Real-ESRGAN (RRDB)', official, torch.rand(1, 3, 180, 320, device=dev)), ('EDVR-V restorer', edvr, torch.rand(1, edvr.num_frame, 3, 180, 320, device=dev))):
    with torch.inference_mode():
        with FlopCounterMode(display=False) as fc: net(x)
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        ms = timeit(lambda: net(x), n=5, warm=2)
    out['networks_720p'][name] = {'GFLOPs': fc.get_total_flops() / 1e9, 'ms': ms, 'peak_GiB': torch.cuda.max_memory_allocated() / 2 ** 30}
print(json.dumps(out, indent=1)); json.dump(out, open('a6000_cost.json', 'w'), indent=1)
