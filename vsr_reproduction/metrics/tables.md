## Reproduction check

| Data | Clip | Ours PSNR / SSIM | Paper PSNR / SSIM | Δ PSNR |
|---|---|---:|---:|---:|
| REDS4, RGB | 000 | 28.01 / 0.8250 | 28.01 / 0.8250 | +0.00 |
| REDS4, RGB | 011 | 32.17 / 0.8864 | 32.17 / 0.8864 | +0.00 |
| REDS4, RGB | 015 | 34.06 / 0.9206 | 34.06 / 0.9206 | +0.00 |
| REDS4, RGB | mean of these 3 | 31.42 / 0.8774 | 31.41 / 0.8773 | +0.00 |
| Vimeo90K-T, Y | all 7824 | 37.61 / 0.9489 | 37.61 / 0.9489 | +0.00 |
| Vimeo90K-T, RGB | all 7824 | 35.79 / 0.9374 | 35.79 / 0.9374 | +0.00 |

Bicubic sanity check (ours: OpenCV; paper: presumably MATLAB bicubic):

| Clip | Ours (OpenCV bicubic) | Paper bicubic |
|---|---:|---:|
| 000 | 24.64 / 0.6529 | 24.55 / 0.6489 |
| 011 | 26.17 / 0.7290 | 26.06 / 0.7261 |
| 015 | 28.61 / 0.8042 | 28.52 / 0.8034 |

## REDS4

**REDS4** (3 clips; held out from EDVR-REDS training)

| Method | PSNR ↑ | SSIM ↑ | PSNR (paper protocol) ↑ | SSIM (paper protocol) ↑ | LPIPS ↓ | tLP100 ↓ | FID ↓ | s/frame |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bicubic | 26.449 | 0.7407 | 26.473 | 0.7287 | 0.4567 | 2.310 | 42.55 | 0.004 |
| Lanczos | 26.576 | 0.7458 | 26.600 | 0.7331 | 0.4590 | 2.350 | 34.48 | 0.015 |
| Temporal [1,2,1] | 23.767 | 0.6550 | 23.786 | 0.6565 | 0.5254 | 7.913 | 83.01 | 0.070 |
| EDSR (Baselines) | 28.649 | 0.8166 | 28.671 | 0.8038 | 0.2755 | 0.423 | 5.90 | 0.371 |
| EDVR-L, Vimeo model | 30.789 | 0.8796 | 30.804 | 0.8682 | 0.2021 | 1.078 | 0.93 | 0.731 |
| EDVR-L, REDS model | 31.404 | 0.8881 | 31.416 | 0.8774 | 0.1797 | 1.056 | 0.87 | 0.742 |
| TecoGAN (as released) | 22.335 | 0.6316 | 22.356 | 0.6240 | 0.1821 | 0.935 | 12.91 | 0.166 |
| TecoGAN (phase-corrected input) | 25.703 | 0.7153 | 25.725 | 0.7014 | 0.3213 | 1.027 | 41.37 | 0.197 |

## Ablations (REDS4)

| Variant | PSNR (paper protocol) ↑ | SSIM ↑ | LPIPS ↓ | tLP100 ↓ | Δ PSNR vs full |
|---|---:|---:|---:|---:|---:|
| EDVR-L, REDS model | 31.416 | 0.8774 | 0.1797 | 1.056 | +0.000 |
| EDVR-L REDS, zero offsets | 27.034 | 0.7635 | 0.3040 | 1.118 | -4.382 |
| EDVR-L REDS, static input | 28.843 | 0.8119 | 0.2494 | 0.427 | -2.573 |
| EDSR (Baselines) | 28.671 | 0.8038 | 0.2755 | 0.423 | -2.745 |

## Temporal consistency (REDS4)

REDS4 3 clips; GT's own warping error 3.360

| Method | tLP100 ↓ | signed tLP100 (0 best) | tOF ↓ | warping error ↓ |
|---|---:|---:|---:|---:|
| Bicubic | 2.310 | -2.310 | 1.075 | 2.409 |
| Temporal [1,2,1] | 7.913 | -7.912 | 3.644 | 4.188 |
| EDSR (Baselines) | 0.423 | -0.220 | 0.850 | 3.145 |
| EDVR-L, REDS model | 1.056 | -1.046 | 0.682 | 2.521 |
| EDVR-L, Vimeo model | 1.078 | -1.058 | 0.705 | 2.487 |
| EDVR-L REDS, static input | 0.427 | -0.140 | 0.823 | 3.360 |
| EDVR-L REDS, zero offsets | 1.118 | +0.702 | 1.057 | 4.721 |

## Speed (320x180 LR -> 1280x720)

| Model | Params (M) | Median latency (ms) |
|---|---:|---:|
| edsr | 1.52 | 14.0 |
| edvr_reds | 20.63 | 179.0 |
| edvr_vimeo | 20.70 | 225.8 |
| bicubic_cpu | 0.00 | 1.7 |

GPU load before/after: {'utilization_and_memory': '0 %, 1952 MiB', 'compute_processes': 4} / {'utilization_and_memory': '100 %, 3946 MiB', 'compute_processes': 4}

## REDS-sample, other 17 clips

**REDS-sample-seen17** (17 clips; EDVR-REDS was trained on these clips)

| Method | PSNR ↑ | SSIM ↑ | PSNR (paper protocol) ↑ | SSIM (paper protocol) ↑ | LPIPS ↓ | tLP100 ↓ | FID ↓ | s/frame |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bicubic | 25.358 | 0.7060 | 25.375 | 0.6916 | 0.5003 | 2.565 | 29.23 | 0.004 |
| Lanczos | 25.499 | 0.7119 | 25.516 | 0.6968 | 0.5018 | 2.732 | 23.53 | 0.013 |
| Temporal [1,2,1] | 21.867 | 0.5825 | 21.880 | 0.5872 | 0.5851 | 9.557 | 63.64 | 0.079 |
| EDSR (Baselines) | 27.356 | 0.7888 | 27.369 | 0.7743 | 0.3044 | 0.724 | 5.58 | 0.207 |
| EDVR-L, Vimeo model | 29.464 | 0.8565 | 29.469 | 0.8434 | 0.2281 | 1.278 | 0.99 | 0.595 |
| EDVR-L, REDS model | 30.308 | 0.8723 | 30.306 | 0.8605 | 0.1911 | 1.195 | 0.86 | 0.499 |
| TecoGAN (as released) | 21.288 | 0.5843 | 21.305 | 0.5749 | 0.2084 | 1.370 | 9.95 | 0.135 |
| TecoGAN (phase-corrected input) | 24.790 | 0.6840 | 24.805 | 0.6680 | 0.3457 | 0.928 | 28.74 | 0.154 |

## REDS validation

**REDS-val30** (30 clips; EDVR-REDS was trained on these clips)

| Method | PSNR ↑ | SSIM ↑ | PSNR (paper protocol) ↑ | SSIM (paper protocol) ↑ | LPIPS ↓ | tLP100 ↓ | FID ↓ | s/frame |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bicubic | 26.384 | 0.7369 | 26.405 | 0.7228 | 0.4856 | 2.760 | 27.36 | 0.004 |
| Lanczos | 26.529 | 0.7427 | 26.549 | 0.7279 | 0.4884 | 2.871 | 21.81 | 0.014 |
| Temporal [1,2,1] | 23.122 | 0.6344 | 23.139 | 0.6369 | 0.5607 | 8.960 | 59.74 | 0.256 |
| EDSR (Baselines) | 28.252 | 0.8048 | 28.268 | 0.7898 | 0.3100 | 0.736 | 5.32 | 0.235 |
| EDVR-L, Vimeo model | 30.296 | 0.8682 | 30.304 | 0.8547 | 0.2316 | 1.364 | 0.71 | 0.720 |
| EDVR-L, REDS model | 30.881 | 0.8779 | 30.885 | 0.8653 | 0.2042 | 1.240 | 0.69 | 0.596 |
| TecoGAN (as released) | 22.265 | 0.6218 | 22.286 | 0.6129 | 0.2037 | 1.411 | 8.90 | 0.188 |
| TecoGAN (phase-corrected input) | 25.792 | 0.7166 | 25.809 | 0.7008 | 0.3377 | 1.125 | 29.00 | 0.161 |

## Seen vs unseen clips (PSNR, paper protocol)

| Clips | Seen by EDVR-REDS in training | EDSR | EDVR Vimeo | EDVR REDS | REDS − Vimeo | Vimeo − EDSR |
|---|---|---:|---:|---:|---:|---:|
| REDS4 (000/011/015) | no | 28.671 | 30.804 | 31.416 | +0.612 | +2.133 |
| REDS-sample other 17 | yes | 27.369 | 29.469 | 30.306 | +0.837 | +2.100 |
| REDS val 30 | yes | 28.268 | 30.304 | 30.885 | +0.581 | +2.036 |

## Vimeo90K-T

**Vimeo90K-T** (7824 clips, centre frame)

| Method | Y PSNR ↑ | Y SSIM ↑ | RGB PSNR ↑ | RGB SSIM ↑ | PSNR (Baselines) ↑ | SSIM (Baselines) ↑ | LPIPS ↓ | FID ↓ | s/clip |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Bicubic | 31.494 | 0.8700 | 29.949 | 0.8498 | 30.015 | 0.8567 | 0.2941 | 44.36 | 0.001 |
| Lanczos | 31.745 | 0.8739 | 30.193 | 0.8539 | 30.266 | 0.8612 | 0.2923 | 36.40 | 0.004 |
| Temporal [1,2,1] | 29.746 | 0.8477 | 28.232 | 0.8229 | 28.259 | 0.8257 | 0.3300 | 43.40 | 0.008 |
| EDSR (Baselines) | 34.869 | 0.9194 | 33.145 | 0.9033 | 33.227 | 0.9102 | 0.1357 | 13.15 | 0.014 |
| EDVR-L, Vimeo model | 37.613 | 0.9489 | 35.791 | 0.9374 | 35.807 | 0.9429 | 0.0921 | 8.29 | 0.085 |
| EDVR-L, REDS model | 36.275 | 0.9401 | 34.335 | 0.9246 | 34.481 | 0.9309 | 0.1002 | 10.12 | 0.069 |
| TecoGAN (as released) | 26.010 | 0.7881 | 24.513 | 0.7573 | 24.495 | 0.7600 | 0.1150 | 8.98 | 0.179 |
| TecoGAN (phase-corrected input) | 30.537 | 0.8515 | 29.010 | 0.8269 | 29.073 | 0.8355 | 0.1959 | 20.98 | 0.174 |



Per-clip Y-PSNR gain edvr_vimeo - edsr: mean +2.744 dB, median +2.681, 10th-90th pct [+1.151, +4.284], positive on 99.7% of clips

## Unsharp masking (Baselines advanced idea)

REDS4 (3 clips), Baselines protocol; unsharp = (1+s)*img - s*GaussianBlur(sigma 1)

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | tLP100 ↓ | signed tLP100 | tOF ↓ | warp error |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bicubic | 26.449 | 0.7407 | 0.4567 | 2.310 | -2.310 | 1.075 | 2.409 |
| Bicubic + unsharp 0.5 | 26.550 | 0.7454 | 0.4405 | 1.966 | -1.966 | 1.083 | 2.667 |
| Bicubic + unsharp 1.0 | 26.626 | 0.7494 | 0.4287 | 1.664 | -1.664 | 1.105 | 2.910 |
| Bicubic + unsharp 2.0 | 26.675 | 0.7528 | 0.4044 | 1.081 | -1.073 | 1.153 | 3.455 |
| Temporal [1,2,1] | 23.767 | 0.6550 | 0.5254 | 7.913 | -7.912 | 3.644 | 4.188 |
| Temporal [1,2,1] + unsharp 0.5 | 23.830 | 0.6584 | 0.5105 | 7.618 | -7.614 | 3.649 | 4.360 |
| Temporal [1,2,1] + unsharp 1.0 | 23.890 | 0.6616 | 0.4949 | 7.317 | -7.312 | 3.635 | 4.574 |
| Temporal [1,2,1] + unsharp 2.0 | 23.974 | 0.6646 | 0.4654 | 6.711 | -6.691 | 3.662 | 5.012 |

## Degradation mismatch: BI vs BD inputs (REDS4)

REDS4, Baselines protocol. BI = MATLAB bicubic LR (REDS bicubic LR); BD = Gaussian blur sigma 1.5 + [::4, ::4] (TecoGAN training degradation)

| Method | PSNR on BI ↑ | PSNR on BD ↑ | Δ | LPIPS on BI ↓ | LPIPS on BD ↓ |
|---|---:|---:|---:|---:|---:|
| Bicubic | 26.449 | 23.929 | -2.521 | 0.4567 | 0.4689 |
| EDSR (Baselines) | 28.649 | 23.026 | -5.623 | 0.2755 | 0.2917 |
| EDVR-L, Vimeo model | 30.789 | 21.282 | -9.507 | 0.2021 | 0.2551 |
| EDVR-L, REDS model | 31.404 | 21.755 | -9.649 | 0.1797 | 0.2274 |
| TecoGAN (as released) | 22.335 | 28.265 | +5.930 | 0.1821 | 0.1416 |

## Blur kernel x sampling phase (REDS4)

REDS4, Baselines protocol, PSNR / LPIPS

| Method | bicubic kernel, centred grid (REDS bicubic LR) | bicubic kernel, top-left grid | Gaussian kernel, centred grid | Gaussian kernel, top-left grid (TecoGAN training) |
|---|---:|---:|---:|---:|
| Bicubic | 26.45 / 0.457 | — | 26.20 / 0.461 | 23.93 / 0.469 |
| EDSR (Baselines) | 28.65 / 0.275 | — | 28.19 / 0.274 | 23.03 / 0.292 |
| EDVR-L, Vimeo model | 30.79 / 0.202 | — | 27.67 / 0.234 | 21.28 / 0.255 |
| EDVR-L, REDS model | 31.40 / 0.180 | — | 29.55 / 0.201 | 21.76 / 0.227 |
| TecoGAN (as released) | 22.33 / 0.182 | 27.79 / 0.163 | — | 28.27 / 0.142 |

### TecoGAN on the three inputs

| Input | PSNR ↑ | SSIM ↑ | LPIPS ↓ | FID ↓ | tLP100 ↓ | signed tLP100 | tOF ↓ | warp error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| REDS bicubic LR (centred grid) | 22.335 | 0.6316 | 0.1821 | 12.91 | 0.935 | +0.889 | 0.941 | 4.081 |
| bicubic kernel, top-left grid | 27.791 | 0.8075 | 0.1630 | 9.53 | 0.924 | +0.857 | 0.822 | 4.032 |
| Gaussian kernel, top-left grid | 28.265 | 0.8196 | 0.1416 | 4.25 | 0.985 | +0.913 | 0.886 | 4.124 |

## Wild videos, protocol A (synthetic x4, Baselines protocol)

| Clip | Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | tLP100 ↓ | signed tLP100 |
|---|---|---:|---:|---:|---:|---:|
| day | Bicubic | 31.593 | 0.8856 | 0.2229 | 0.694 | -0.692 |
| day | Lanczos | 31.925 | 0.8910 | 0.2184 | 0.678 | -0.675 |
| day | Temporal [1,2,1] | 30.043 | 0.8569 | 0.2716 | 2.099 | -0.613 |
| day | EDSR (Baselines) | 35.531 | 0.9384 | 0.1038 | 0.605 | +0.599 |
| day | EDVR-L, Vimeo model | 38.571 | 0.9663 | 0.0540 | 0.322 | +0.295 |
| day | EDVR-L, REDS model | 36.751 | 0.9573 | 0.0742 | 0.588 | +0.553 |
| day | TecoGAN (as released) | 25.965 | 0.7941 | 0.1048 | 0.701 | +0.692 |
| day | TecoGAN (phase-corrected input) | 30.313 | 0.8579 | 0.1614 | 0.395 | -0.278 |
| night | Bicubic | 33.300 | 0.9328 | 0.1550 | 0.519 | -0.519 |
| night | Lanczos | 33.489 | 0.9342 | 0.1514 | 0.482 | -0.481 |
| night | Temporal [1,2,1] | 31.809 | 0.9217 | 0.1758 | 2.760 | -1.034 |
| night | EDSR (Baselines) | 36.442 | 0.9585 | 0.0710 | 0.212 | +0.201 |
| night | EDVR-L, Vimeo model | 38.727 | 0.9734 | 0.0435 | 0.332 | +0.145 |
| night | EDVR-L, REDS model | 37.958 | 0.9695 | 0.0541 | 0.332 | +0.297 |
| night | TecoGAN (as released) | 27.791 | 0.8814 | 0.0790 | 0.745 | +0.745 |
| night | TecoGAN (phase-corrected input) | 32.264 | 0.9186 | 0.1073 | 0.325 | -0.175 |

## Wild videos, protocol B (native crop, no ground truth)

| Clip | Method | sharpness | vs Bicubic | warp error (input motion) ↓ | s/frame |
|---|---|---:|---:|---:|---:|
| day | Bicubic | 8.637 | +0.0% | 0.855 | 0.008 |
| day | Lanczos | 8.604 | -0.4% | 0.864 | 0.027 |
| day | Temporal [1,2,1] | 7.003 | -18.9% | 2.297 | 0.835 |
| day | EDSR (Baselines) | 8.907 | +3.1% | 0.971 | 0.091 |
| day | EDVR-L, Vimeo model | 9.163 | +6.1% | 0.995 | 1.018 |
| day | EDVR-L, REDS model | 9.471 | +9.7% | 1.077 | 0.875 |
| day | TecoGAN (as released) | 10.310 | +19.4% | 1.265 | 0.268 |
| night | Bicubic | 7.666 | +0.0% | 0.643 | 0.006 |
| night | Lanczos | 7.651 | -0.2% | 0.651 | 0.027 |
| night | Temporal [1,2,1] | 6.743 | -12.0% | 2.731 | 0.109 |
| night | EDSR (Baselines) | 7.983 | +4.1% | 0.726 | 0.086 |
| night | EDVR-L, Vimeo model | 8.436 | +10.1% | 0.853 | 0.682 |
| night | EDVR-L, REDS model | 8.825 | +15.1% | 0.909 | 0.966 |
| night | TecoGAN (as released) | 9.782 | +27.6% | 1.039 | 0.134 |

## PCD offsets and TSA attention (REDS4, every 10th frame)

| Neighbour | flow (moving px) | offset magnitude | cos(offset, flow) | EPE moving | EPE visible | EPE occluded | occluded % | attention | rel. attention visible | rel. attention occluded |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| t-2 | 6.93 | 5.42 | 0.894 | 2.48 | 1.78 | 5.36 | 9.6 | 0.253 | 0.765 | 0.654 |
| t-1 | 4.03 | 3.49 | 0.931 | 1.07 | 0.50 | 2.95 | 7.7 | 0.264 | 0.794 | 0.710 |
| t+0 (reference) | — | — | — | — | — | — | — | 0.336 | 1 | 1 |
| t+1 | 3.41 | 3.04 | 0.954 | 0.76 | 0.42 | 2.83 | 7.9 | 0.265 | 0.799 | 0.673 |
| t+2 | 6.48 | 4.80 | 0.908 | 2.48 | 1.67 | 6.58 | 11.6 | 0.255 | 0.775 | 0.624 |
