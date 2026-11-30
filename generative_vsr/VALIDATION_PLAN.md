# Pre-registered validation 1: multi-sample averaging + gated detail transfer

Written before the run (2026-11-26). The SHA-256 of the original plan was recorded before any result existed (the hash files are
archived and not part of this release); the plan was not changed afterwards, and deviations were reported separately.

## Method under test (frozen)

Chosen on REDS4 clips 000, 011, 015 (mild and hard), not tuned afterwards:

- Regression base R: EDVR fine-tuned with the same online degradations (`ft_edvr.pt`).
- Generative model: STAR + LoRA C (`lora_c.pt`), official sampling settings (CFG 7.5, noise 900, 15 steps), seeds 666, 1234, 7 and 99,
  i.e. K = 4 samples averaged per frame into M.
- Output = R + g · HP_σ(M − R) with σ = 2; g = 1 / (1 + (u/τ)²), where u is the luma standard deviation of the four samples (Gaussian
  smoothing σ = 4) and τ = 2 × the median of u over all test frames of that degradation level. No ground truth is used and there are
  no tuned parameters.
- Implementation: `gated_fuse.py --config gated=mean,disagree,2`.

## Validation data (never used before)

- All 30 REDS `val_sharp` clips (000–029), frames 40–47 (8 frames), centre crop 640×336 (rows 192–527, columns 320–959; STAR needs a
  height of 64n−48 and a width that is a multiple of 64), as ground truth.
- Degradations: mild, hard and unseen from `make_degraded_lr.py`, with the same parameters as the REDS4 experiments.
- These 30 clips were never used for training, tuning or analysis. LoRA C and both fine-tuned models were trained on the 15
  REDS-sample clips only.
- Leakage: the official EDVR-REDS weights were pre-trained on data that includes REDS val, so the official EDVR and the fine-tuned
  EDVR have seen this content (we measured this leakage at about 0.2 dB). The gated method uses the fine-tuned EDVR as its base and is
  affected in the same way. STAR, LoRA C and Real-ESRGAN have not seen it.

**Revision before the run:** the first draft used Vimeo90K-T, but our copy of its `target` set only contains the middle frame im4 of
each clip, with no 7-frame ground truth, so synthetic degradation and temporal metrics were impossible. The plan was changed to REDS val
before any result was produced.

## Baselines

Official EDVR-REDS, fine-tuned EDVR, official Real-ESRGAN, fine-tuned Real-ESRGAN, official STAR (seed 666), STAR + LoRA C single
sample (seed 666). Secondary baseline: the same configuration gated by texture instead of sample disagreement
(`tex=mean,texture,2`).

## Metrics

RGB PSNR, LPIPS (AlexNet) and warping error (`eval_frames.py --temporal-extra`), averaged per clip and then over the 30 clips.

## Pass criteria

**Main hypothesis H1 (beats the matched regression model on all three metrics):** at each of the mild, hard and unseen levels, the
gated method, compared with the fine-tuned EDVR, has

1. a higher mean PSNR;
2. a lower mean LPIPS, with lower LPIPS on at least 20/30 clips (one-sided sign test, p < 0.05);
3. a lower mean warping error.

H1 passes only if all 9 comparisons hold; any failure is reported per level and per metric.

**Secondary hypotheses (do not affect H1):**

- H2: the gated method has a higher PSNR than official STAR, the single LoRA C sample and both Real-ESRGAN models at all three levels.
- H3: the calibration ratio R of LoRA C (`calibration_probe.py`, seeds 666 and 1234) is larger at hard than at mild; official STAR has a
  smaller R than LoRA C at mild (STAR is also run with seed 1234).
- H4 (exploratory, no predicted direction): sample-disagreement gating vs. texture gating.

## Scope of claims

We cannot compare against all published methods on public real-world VSR benchmarks with our compute. The only claims are that the
hypotheses hold or fail against the strongest baselines we can run with the same training data (including the official STAR weights,
ICCV 2025).

**Outcome:** H1 failed (7/9; mild PSNR and warp error, unseen LPIPS 19/30); H2 and H3 held.
