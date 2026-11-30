# Pre-registered validation 4: RDG-S (temporally stabilised RDG) vs. diffusion VSR

Written before the validation data were generated (2026-11-27). The SHA-256 of this plan, the verdict script and the relevant code
were recorded beforehand (archived, not part of this release); the plan was not changed afterwards.

## Background

- **Already validated:** RDG-C-T passed the pre-registered tests of validations 2 and 3 — better PSNR and warping error than the matched
  fine-tuned Real-ESRGAN, with no worse LPIPS.
- **Where it still loses:**
  - Its warping error is higher than that of the diffusion model: in validation 2 at hard / unseen, STAR + LoRA C has 3.55 / 2.85 and
    RDG-C-T 4.54 / 4.21.
  - On phone night footage RDG flickers more than Real-ESRGAN.
- **Development findings (REDS4 000/011/015, 32 frames each, local machine):**
  - **Source of flicker:** mostly the generator, not the restorer. Stabilising the restoration first and then generating lowers the warp
    error by only 3–8%.
  - **Whole-frame filtering:** flow-guided recursive filtering of the whole RDG-C-T output (`stabilize.py`) lowers the warp error by
    30–40% and raises PSNR by 0.1–0.3 dB, while LPIPS worsens by about 0.01–0.02.
- **Choice of the strength a:** rule fixed in advance — among {0.3, 0.4, 0.5, 0.6, 0.7}, choose the value with the most wins against
  STAR + LoRA C over mild, hard, unseen × PSNR, LPIPS, warp; ties go to the smaller a.
  - a = 0.4 wins 7/9 and is selected.
  - It wins everything at mild and hard; at unseen it wins only LPIPS, and only as a tie (.3568 vs .3571).

## Method (fixed in advance)

- **RDG-S (seed s):** `stabilize.py --a 0.4` applied to the output of RDG-CV-T (seed s).
  - RDG-CV-T as in validation 3: restorer fine-tuned EDVR-V (`ft_edvr_v.pt`); re-sampling with `redegrade.py`; generator
    `ft_rdgv_s{s}.pt`; fusion σ = 4, gain 1.25, a = 0.5.
  - Seeds s ∈ {0, 1}; no model is retrained.
- **Baselines:**
  - Official STAR (seed 666); STAR + LoRA C (`lora_c.pt`, seed 666), both run on the server as in validation 2.
  - Fine-tuned Real-ESRGAN (seed 0, `ft_rrdb.pt`); fine-tuned EDVR-V; RDG-CV-T (seeds 0 and 1).

## Validation data (never used before)

- **Content:** all 30 REDS `val_sharp` clips, frames 20–27, bottom-right crop 640×336 (rows 384–719, columns 640–1279).
  - No temporal overlap with the earlier rounds (0–7, 40–47, 80–87).
  - No spatial overlap with validation 2 (bottom-left); partial overlap with validation 1 (centre, rows 192–527, columns 320–959): rows
    384–527, columns 640–959.
- **Degradations:** mild, hard and unseen from `make_degraded_lr.py`, parameters and seed rule unchanged.
- **Exploratory degradations:** phone_day and phone_night from `phone_degrade.py` (simulated phone denoising; night also darkens the
  ground truth by 0.55). Only non-diffusion methods are run on these.
- **Leakage:** no model has seen REDS val.
- **Only allowed checks:** correct frame counts and sizes of the inference outputs.

## Metrics

- RGB PSNR, LPIPS (AlexNet) and warping error (`eval_frames.py --temporal-extra`, ground-truth flow), averaged per clip and then over the
  30 clips.
- Computed locally with the same versions as on the server (lpips 0.1.4); a single-clip check gave an LPIPS difference of 3e-6 and
  identical PSNR and warp error.
- FID is not computed.

## Pass criteria

**H1 (main; passes only if all 12 comparisons hold):** for each seed s ∈ {0, 1} and each of mild and hard, RDG-S (seed s) compared with
STAR + LoRA C has

1. a higher mean PSNR, and a higher PSNR on at least 20/30 clips;
2. a lower mean LPIPS, and a lower LPIPS on at least 20/30 clips;
3. a lower mean warping error, and a lower warping error on at least 20/30 clips.

**Secondary hypotheses (do not affect H1):**

- **H2:** at each of mild, hard and unseen, RDG-S (seed 0) has a higher mean PSNR, lower mean LPIPS and lower mean warping error than
  official STAR (9 comparisons).
- **H3:** at each of mild, hard and unseen, RDG-S (seed 0) vs. the fine-tuned Real-ESRGAN: higher mean PSNR and higher on at least 20/30
  clips; lower mean warp error and lower on at least 20/30 clips (6 comparisons). LPIPS is reported only; RDG-S is expected to be worse
  by 0.01–0.02.
- **H4 (exploratory; predictions written here, not counted):**
  - **unseen vs. LoRA C:** RDG-S is not expected to win all three metrics.
  - **phone_day, phone_night:** RDG-S is expected to have a lower warp error than the fine-tuned Real-ESRGAN and RDG-CV-T.
  - **phone_night check:** record the warp difference between RDG-CV-T and the fine-tuned Real-ESRGAN, to see whether the phone-night
    failure appears on simulated data with ground truth (it did not on the development set).

The verdict is computed mechanically by `val_verdict4.py`.

## Scope

- Only against the strongest baselines we can run. STAR is a diffusion VSR model (ICCV 2025); LoRA C is STAR fine-tuned by us on the same
  degradations. This is not a state-of-the-art comparison on a public benchmark.
- All four rounds come from different frame ranges of REDS val.
- RDG-S and RDG-C-T are two points on the perception–temporal trade-off of the same method; we do not claim that one point beats every
  baseline on every metric.

**Outcome:** H1 failed (10/12: at hard the warp error tied, 16/30 clips); mild won all three metrics (27.09 / 0.275 / 2.93 vs.
26.13 / 0.330 / 4.10). H2 held at 8/9 (unseen warp lost); H3 held 6/6.
