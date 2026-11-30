# EDVR and TecoGAN reproduction

A self-written re-implementation used to learn multi-frame and GAN-based VSR before the research began. We run **EDVR-L ×4** with the
official weights through our own network code, check the numbers against the paper, compare with the [baselines](../baselines/), and
look inside the network (how PCD deformable alignment handles motion, how TSA attention weights the neighbours). **TecoGAN** is ported
from its TensorFlow 1 graph and checked element-wise.

## Reproduction check

| Data | Ours PSNR / SSIM | Paper PSNR / SSIM |
|---|---:|---:|
| REDS4 (000, 011, 015), RGB | 31.42 / 0.8774 | 31.41 / 0.8773 |
| Vimeo90K-T, all 7824 clips, Y | 37.61 / 0.9489 | 37.61 / 0.9489 |
| Vimeo90K-T, all 7824 clips, RGB | 35.79 / 0.9374 | 35.79 / 0.9374 |

Per clip the match is exact to 0.01 dB. All tables (REDS4, REDS-sample, REDS val, Vimeo90K-T, ablations, temporal consistency,
speed, TecoGAN sampling-grid study, unsharp masking): [`metrics/tables.md`](metrics/tables.md).

## What we learned

- **Alignment carries EDVR.** Zeroing the PCD offsets costs 4.38 dB on REDS4; feeding a static window costs 2.57 dB, leaving EDVR at
  the level of single-frame EDSR.
- **Accuracy vs. temporal stability.** EDVR has the best PSNR / LPIPS / FID but a higher tLP than EDSR; the signed tLP shows that this
  is temporal over-smoothing, not flicker.
- **TecoGAN is sensitive to the sampling grid.** It was trained on a top-left `[::4, ::4]` grid, while the REDS bicubic LR is
  centred — a 1.5 HR-pixel offset. Feeding it phase-corrected input raises its REDS4 PSNR by 3.4 dB (22.34 → 25.70): the degradation
  mismatch, not the architecture, dominates its score.

## Files

| File | Role |
|---|---|
| `edvr_arch.py` | EDVR inference network (PCD + TSA + 40 residual blocks), BasicSR parameter names, **strict** loading; DCNv2 via `torchvision.ops.deform_conv2d` (no CUDA extension); BasicSR window padding; tiled inference |
| `run_edvr.py` | One clip → lossless PNG, `metrics.json` (two PSNR/SSIM protocols), optional preview |
| `methods.py` | One interface for the baselines, the two EDVR models and two inference-time ablations |
| `metrics.py` | Both full-reference protocols on GPU in float64 with CPU reference implementations (`python metrics.py` self-tests); MATLAB-compatible bicubic |
| `benchmark.py`, `vimeo_benchmark.py` | Multi-method, multi-clip evaluation: PSNR / SSIM (two protocols), LPIPS, tLP100, FID, optional tOF and warp error |
| `analyze_edvr.py` | PCD offsets vs. optical flow, TSA attention statistics, parameters and latency |
| `temporal_metrics.py` | tLP100 and its signed version (flicker vs. over-smoothing), tOF, ground-truth-flow warping error |
| `check_degradation.py`, `make_phase_lr.py`, `make_bd_lr.py`, `shift_search.py` | Degradation and sampling-grid diagnostics |
| `tecogan_arch.py`, `tecogan_verify_tf.py`, `tecogan_check.py` | PyTorch port of TecoGAN and element-wise checks against the official TF1 graph |
| `vimeo_motion.py`, `prepare_wild.py`, `wild_nogt.py` | Motion statistics; preparation and no-reference evaluation of self-recorded clips |
| `figures.py`, `summarize.py`, `summarize_all.sh` | Figures and tables generated from raw JSON (no hand-copied numbers) |
| `LICENSE-BasicSR` | Licence of BasicSR (Apache-2.0), whose network design the code follows |

## Usage

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r vsr_reproduction/requirements.txt

python vsr_reproduction/run_edvr.py --input $DATA/train_sample_bicubic/000 --gt $DATA/train_sample_sharp/000 \
  --output OUT/reds4_000_edvr --checkpoint EDVR_L_x4_SR_REDS_official-9f5f5039.pth

python vsr_reproduction/benchmark.py --name REDS4 --lr-root $DATA/train_sample_bicubic --gt-root $DATA/train_sample_sharp \
  --clips 000 011 015 --edsr-checkpoint EDSR_Mx4_f64b16_DIV2K_official-0c287733.pth \
  --edvr-reds-checkpoint EDVR_L_x4_SR_REDS_official-9f5f5039.pth \
  --edvr-vimeo-checkpoint EDVR_L_x4_SR_Vimeo90K_official-162b54e4.pth --out OUT/reds4_benchmark.json
```

- Each output frame is predicted from a 5-frame window (7 for the Vimeo model); missing neighbours at clip ends use BasicSR's
  `reflection_circle` padding (`--padding` to change).
- `--tile 128` runs tiled inference for large frames; full-frame inference is used for all reported numbers.
- With `--gt`, `metrics.json` records both the baselines protocol (RGB, `--crop`, skimage SSIM) and the paper protocol (BasicSR, no
  crop, Gaussian-window SSIM). Their SSIM windows differ; do not mix them.

Tested with torch 2.11, torchvision 0.26, OpenCV 5.0, NumPy 2.5, scikit-image 0.26, lpips 0.1.4, torchmetrics 1.9 on an RTX A6000.
Weights are the official EDVR checkpoints in BasicSR format and are not included.
