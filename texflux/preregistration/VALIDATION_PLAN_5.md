# Pre-registered validation 5: transport schemes for recursive propagation

Written before any validation-5 data (ground-truth crops, inference, metrics) existed, 2026-11-28.

- This plan, `val_verdict5.py`, `../eptp/eptp.py`, `../experiments/benchmark/{sweep.py,frontier.py,run_val5.sh,crop_val5.py}` and the
  three checkpoints were hashed (SHA-256) beforehand; the hash file is archived and not part of this release.
- These files were not changed after the results.

## 1. Question

Flow-guided recursive propagation (RDG-S) moves the previous state into the current frame by bilinear interpolation. Theory and the
synthetic experiments E1–E5 indicate:

1. Bilinear interpolation dissipates inside the recursion; the steady-state amplitude is |(1−a)/(1−aĤ)|. BFECC makes the amplitude error
   second order and never amplifies; with a min–max limiter the scheme is bounded in ℓ∞ for any flow.
2. Energy correction also restores incoherent (hallucinated) texture: in E2 the incoherent energy rises from 0.11 to 0.45 and flicker by
   25–32%.

This round tests the consequences on real generative VSR outputs.

## 2. Development (REDS4 000/011/015, 32 frames; already seen, used only to freeze the configuration)

Relative to bilinear plain (L), at equal warp error. Each cell: LPIPS gain (positive = better) / PSNR change.

| Scheme | mild | hard | unseen |
|---|---|---|---|
| C cubic plain | +0.0066 / −0.19 dB | +0.0057 / −0.15 dB | +0.0068 / −0.08 |
| B BFECC bilinear + limiter | +0.0054 / −0.09 | +0.0047 / −0.08 | +0.0048 / −0.05 |
| BC BFECC cubic + limiter | +0.0081 / −0.16 | +0.0062 / −0.13 | +0.0067 / −0.07 |
| CE cubic + energy correction (cap 1.3) | +0.0054 / −0.36 | +0.0091 / −0.31 | +0.0130 / −0.20 |

The LPIPS gain is positive on every development clip at mild and hard, but PSNR is lower on every clip. This round therefore states the
PSNR cost as a **prediction** (H2) instead of "PSNR does not drop", the original assumption, which the development set refuted.

**Choice of the main scheme:** BC, because both BFECC variants are limited, BC had the larger LPIPS gain on the development set, and the
choice was made before seeing any validation data. B is the secondary hypothesis H1b.

## 3. Data

- **Content:** all 30 REDS `val_sharp` clips (000–029), **frames 56–71 (16 frames)**, top-left crop 640×336 (rows 0–335, columns 0–639).
  The earlier rounds used frames 0–7, 20–27, 40–47 and 80–87, so these frames are new; **the scenes are the same as in the earlier
  rounds** (a limitation).
- **Degradations:** mild, hard and unseen from `generative_vsr/make_degraded_lr.py`; random seeds determined by clip and level, as before.
- **Only allowed checks:** frame count (16), size (336×640), clip count (30).

## 4. Method and configurations (frozen)

- **Pipeline:** EDVR-V restoration → re-sampling → RDG generator (`ft_rdgv_s0.pt`) → band fusion (RDG-CV-T: σ = 4, gain 1.25, detail
  recursion a = 0.5). This is **input 1 (rdg)**.
- **Input 2 (rrdb):** the output of the matched fine-tuned Real-ESRGAN (`ft_rrdb.pt`) on the degraded LR, without fusion, to test
  plug-in use.
- **Transports:** `texflux/eptp/eptp.py`, DIS flow estimated on the input frames, forward–backward occlusion check. Every scheme runs at
  a ∈ {0.4, 0.6, 0.8}.

| Name | Interpolation | Transport | Limiter | Energy cap | Inputs |
|---|---|---|---|---|---|
| L | bilinear | plain | — | 1 (off) | rdg, rrdb |
| C | cubic | plain | — | 1 | rdg |
| B | bilinear | BFECC | yes | 1 | rdg, rrdb |
| BC | cubic | BFECC | yes | 1 | rdg, rrdb |
| Bn | bilinear | BFECC | no | 1 | rdg |
| CE | cubic | plain | — | 1.3 | rdg, rrdb |
| BE | bilinear | BFECC | yes | 1.3 | rdg |

L at a = 0.4 is pixel-identical to RDG-S (validation 4). Commands: `run_val5.sh`.

## 5. Metrics and statistics

- **Metrics:** RGB PSNR, LPIPS (AlexNet), warp error (ground-truth flow), via `generative_vsr/eval_frames.py --temporal-extra --no-fid`,
  per clip, the 30 clips weighted equally.
- **Frontier gain (`frontier.py`):** for each clip, the (warp, metric) points of a scheme at the three values of a are joined into a
  polyline, likewise for the reference. Over 50 points of the overlapping warp range we average
  FG = LPIPS_ref − LPIPS_X (positive = X better) and PG = PSNR_X − PSNR_ref. Without overlap the clip counts as a non-win.
- **Decision:** count clips; ≥ 20/30 holds (one-sided sign test p ≈ 0.049). Means and bootstrap 95% intervals are reported for
  reference.

## 6. Hypotheses (decided mechanically by `val_verdict5.py`)

| ID | Statement | Holds if |
|---|---|---|
| **H1 (main)** | On rdg input, BC has lower LPIPS than L at equal warp | FG > 0 on ≥ 20/30 clips at **every** level |
| H1b | The same for B | as above |
| H2 (predicted cost) | On rdg input, BC has **lower** PSNR than L at equal warp | PG < 0 on ≥ 20/30 clips at every level |
| H3 (energy correction) | With the same cubic plain transport, energy correction (CE) lowers PSNR at equal warp relative to none (C) | PG(CE vs. C) < 0 on ≥ 20/30 clips at every level |
| H4 (second generator) | On rrdb input, BC has lower LPIPS than L at equal warp | FG > 0 on ≥ 20/30 clips at mild and hard |

Reported only: Bn vs. B (effect of the limiter), BE, CE vs. L, and the mean metrics of every scheme at every a.

## 7. Interpretation rules (fixed in advance)

- **H1 and H2 hold:** the better transport pushes the LPIPS–warp frontier outward at a PSNR cost; the claim is "better on the
  perception–temporal plane", **not** "all three metrics improve".
- **H1 fails:** "transport order is not the bottleneck at real flow accuracy" (E4 hinted at this), reported as a negative result.
- **H3 holds:** energy correction trades fidelity for LPIPS; it is reported as a control, not a contribution.
- **No STAR / LoRA C re-run** in this round; validation-4 numbers come from other frames and are not compared in the same table.

## 8. Resources

Server: only the cropping (about 0.2 GB in our own temporary directory), deleted after download. Local: inference on an 8 GB GPU;
propagation and evaluation on CPU and GPU.

**Outcome:** all five hypotheses held (H1 28/27/29 of 30; H1b 29/29/30; H2 30/30 at every level; H3 30/30; H4 30/30 and 21/30).
