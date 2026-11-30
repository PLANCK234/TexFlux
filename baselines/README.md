# Baselines

Self-written classical and single-frame baselines for ×2/×3/×4 video super-resolution, written to learn the problem before the
research began:

| Method | What it does |
|---|---|
| `bicubic`, `lanczos` | OpenCV interpolation per frame |
| `temporal` | bicubic, then a weighted average of neighbouring frames (default 1:2:1, ends replicated, optional unsharp mask). No motion compensation, so moving regions ghost. |
| `edsr` | EDSR baseline (16 residual blocks, 64 channels) per frame, loading the authors' pretrained weights strictly |

## Files

| File | Role |
|---|---|
| `run.py` | Video file or frame folder → lossless PNG frames, `metrics.json` (PSNR / SSIM), optional MP4 preview |
| `edsr.py` | EDSR baseline network (follows the authors' design; licence in `LICENSE-EDSR`) |
| `eval_perceptual.py` | LPIPS, tLP and FID for saved frame folders |
| `eval_vimeo_center.py` | Centre-frame evaluation for Vimeo90K-T |
| `make_comparison.py` | Same-frame zoomed patch comparisons |
| `make_demo.py` | Synthetic toy clip for a pipeline check |

## Usage

```bash
pip install -r baselines/requirements.txt   # plus torch for EDSR
python baselines/make_demo.py               # toy data in demo_data/ (only for checking the pipeline)
python baselines/run.py --input demo_data/lr --gt demo_data/hr --output OUT/bicubic --method bicubic --scale 4 --crop 4 --fps 12
python baselines/run.py --input demo_data/lr --gt demo_data/hr --output OUT/edsr --method edsr --scale 4 --crop 4 \
  --checkpoint edsr_baseline_x4-6b446fab.pt
```

EDSR weights come from the [authors' repository](https://github.com/sanghyun-son/EDSR-PyTorch)
([×2](https://cv.snu.ac.kr/research/EDSR/models/edsr_baseline_x2-1bc95232.pt),
[×3](https://cv.snu.ac.kr/research/EDSR/models/edsr_baseline_x3-abf2a44e.pt),
[×4](https://cv.snu.ac.kr/research/EDSR/models/edsr_baseline_x4-6b446fab.pt)); BasicSR-format ×4 weights are also accepted.
No weights are included.

Options: `--device cuda`, `--weights 1,2,1` (odd number of non-negative temporal weights, normalised), `--unsharp 0.3`. Output folders
must be empty or new.

## Metric protocol

PSNR is computed on RGB with peak 255 and averaged over frames; SSIM is the mean over RGB channels; `--crop` removes that many HR pixels
per edge. This is **not** the Y-channel protocol used by most papers, so numbers are not directly comparable with published tables (the
EDVR reproduction in `../vsr_reproduction/` reports both). Identical frames give infinite PSNR, stored as `null`. Timings include I/O.

## Results

`metrics/` holds LPIPS / tLP / FID on REDS clip 000 and PSNR / SSIM / LPIPS on Vimeo90K-T clip 00001/0266; `figures/` holds the
patch comparisons. On these samples EDSR is clearly best (Vimeo centre frame: 32.43 dB vs. 29.09 dB bicubic), and unaligned temporal
averaging is worse than bicubic. Full-dataset numbers for all baselines are in `../vsr_reproduction/metrics/tables.md`.
