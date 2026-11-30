"""Unit test of the coordinate convention of DGAF-VSR's released `flow_warp` (review item 4.5).

`flow_warp_released` is copied verbatim (comments shortened) from DGAF-VSR, examples/dgafvsr/util/flow_utils.py
(https://github.com/tszssong/DGAF-VSR, Apache License 2.0). It normalises pixel coordinates with (W - 1) but calls
grid_sample(..., align_corners=False), whose un-normalisation is ((x_n + 1) W - 1) / 2. The composition samples at
    x' = x W/(W-1) - 1/2      (in pixels of the grid the warp runs on).
In DGAF-VSR the warp runs on the x4 up-sampled latent grid, so the offset is -1/2 sub-pixel = -1/8 latent pixel, plus a scale
error W/(W-1) (+1 sub-pixel across the width). The tests below check this on an impulse, a checkerboard, an integer and a
sub-pixel shift, and compare with the align_corners=True convention (exact). Run: python test_dgaf_flow_warp.py
"""
import torch
import torch.nn.functional as F


def flow_warp_released(x, flow, interp_mode='bilinear', padding_mode='zeros'):
    assert x.size()[-2:] == flow.size()[1:3]
    _, _, H, W = x.size()
    grid_y, grid_x = torch.meshgrid(torch.arange(0, H), torch.arange(0, W), indexing='ij')
    grid = torch.stack((grid_x, grid_y), 2).float()
    grid = grid.type_as(x)
    vgrid = grid + flow
    vgrid_x = 2.0 * vgrid[:, :, :, 0] / max(W - 1, 1) - 1.0
    vgrid_y = 2.0 * vgrid[:, :, :, 1] / max(H - 1, 1) - 1.0
    vgrid_scaled = torch.stack((vgrid_x, vgrid_y), dim=3)
    return F.grid_sample(x, vgrid_scaled, mode=interp_mode, padding_mode=padding_mode, align_corners=False)


def flow_warp_exact(x, flow):
    _, _, H, W = x.size()
    gy, gx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
    v = torch.stack((gx, gy), 2).float() + flow
    g = torch.stack((2 * v[..., 0] / (W - 1) - 1, 2 * v[..., 1] / (H - 1) - 1), -1)
    return F.grid_sample(x, g, mode='bilinear', padding_mode='zeros', align_corners=True)


def ramp(H=8, W=64):  # value = x coordinate: a warp returns the sampled x position directly
    return torch.arange(W, dtype=torch.float32).repeat(H, 1)[None, None]


def main():
    H, W = 8, 64
    x = ramp(H, W)
    zero = torch.zeros(1, H, W, 2)
    # 1) zero flow on a ramp: the released warp samples at x W/(W-1) - 1/2 (interior pixels)
    s = flow_warp_released(x, zero)[0, 0, 4, 1:-1]
    pred = torch.arange(1, W - 1).float() * W / (W - 1) - 0.5
    assert torch.allclose(s, pred, atol=1e-4), (s[:5], pred[:5])
    assert torch.allclose(flow_warp_exact(x, zero)[0, 0, 4, 1:-1], torch.arange(1, W - 1).float(), atol=1e-4)
    # 2) impulse: zero flow does not return the impulse; it is split over two pixels
    imp = torch.zeros(1, 1, H, W); imp[..., 4, 20] = 1
    r = flow_warp_released(imp, zero)[0, 0, 4]
    nz = {i: round(float(r[i]), 3) for i in range(W) if r[i] > 1e-6}
    assert len(nz) == 2, nz
    assert torch.allclose(flow_warp_exact(imp, zero), imp, atol=1e-6)
    # 3) checkerboard (Nyquist): zero flow attenuates it (half-pixel blend), the exact warp preserves it
    cb = ((torch.arange(W)[None] + torch.arange(H)[:, None]) % 2).float()[None, None]
    amp_rel = float((flow_warp_released(cb, zero)[0, 0, 2:-2, 8:-8] - 0.5).abs().mean() * 2)
    amp_ex = float((flow_warp_exact(cb, zero)[0, 0, 2:-2, 8:-8] - 0.5).abs().mean() * 2)
    assert amp_ex > 0.999 and amp_rel < 0.6, (amp_rel, amp_ex)  # offset varies with x (scale error), mean blend < 1
    # 4) integer shift by +3 px (flow = +3): exact warp samples x + 3; the released one x W/(W-1) + 3 W/(W-1) - 1/2
    f3 = zero.clone(); f3[..., 0] = 3
    s3 = flow_warp_released(x, f3)[0, 0, 4, 2:-6]
    xs = torch.arange(2, W - 6).float()
    assert torch.allclose(s3, (xs + 3) * W / (W - 1) - 0.5, atol=1e-4)
    # 5) sub-pixel shift 0.25 px
    fq = zero.clone(); fq[..., 0] = 0.25
    sq = flow_warp_released(x, fq)[0, 0, 4, 2:-4]
    xs = torch.arange(2, W - 4).float()
    assert torch.allclose(sq, (xs + 0.25) * W / (W - 1) - 0.5, atol=1e-4)
    print('released flow_warp samples at x*W/(W-1) - 0.5 on its grid: confirmed on ramp, impulse', nz,
          f'checkerboard amplitude {amp_rel:.3f} (exact warp {amp_ex:.3f}), integer and sub-pixel shifts')


if __name__ == '__main__':
    main()
