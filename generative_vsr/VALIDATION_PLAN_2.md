# Pre-registered validation 2: Restore → Re-sample → Generate (RDG)

Written before any evaluation on the second validation set (2026-11-26). Inference of the methods had started on the server, but no
metric had been computed. The SHA-256 of the original plan was recorded beforehand (archived, not part of this release); the plan was
not changed afterwards.

## Motivation: two assumptions we change

1. **Super-resolution is one mapping.** A per-frame GAN works directly on noisy, compressed LR frames; the noise differs from frame to
   frame, so the generated detail changes too (flicker), and quality drops with the degradation. RDG uses three steps: restore with a
   multi-frame regression model, re-sample the restoration back to the LR grid at the mildest corner of the generator's training
   degradation, and only then generate detail.
2. **The generator should be trained on degraded LR.** At test time the generator sees "restored then re-sampled" LR, a different
   distribution. RDG-C trains the generator directly on such inputs (cascade training). Training data, steps, losses, learning rate and
   seed are the same as for the fine-tuned Real-ESRGAN; only the input differs.

## Method under test (frozen)

- Restorer R: fine-tuned EDVR (`ft_edvr.pt`).
- Re-sampling: `redegrade.py` with (blur 0.1, noise 0, JPEG 95), the mildest corner of the generator's training range (0.1–2.5, 0–10,
  40–95). Fixed in advance, not tuned.
- Generator G: `ft_rdg.pt` (`finetune_baseline.py --arch rrdb --cascade ft_edvr.pt`, initialised from the official Real-ESRGAN, 5000
  steps, EMA 0.999, seed 0). Trained once; no checkpoint selection.
- **Main method RDG-C-T:** low band from R, band above σ = 4 from G, high-band gain 1.25, recursive propagation along DIS flow
  estimated on R (a = 0.5, occlusions removed by a forward–backward check). Implementation:
  `eval_frames.py --source ftedvr=R --method rdgc=G --fuse rdgct=ftedvr,rdgc,4,1.25,0.5`.
- Secondary methods: RDG-C (G itself); RDG (the fine-tuned Real-ESRGAN applied to the re-sampled LR, no extra training).

**How the configuration was chosen (development set REDS4 000/011/015, three levels):** σ, gain and a were swept over a 3×2×2 grid of
12 settings on RDG, and two of them were tried on RDG-C. The rule was "lowest warp error whose LPIPS is not above that of the
fine-tuned Real-ESRGAN". Development results (PSNR / LPIPS / warp):

| Level | Fine-tuned Real-ESRGAN | RDG-C | RDG-C-T |
|---|---|---|---|
| mild | 24.52 / .196 / 6.62 | 24.76 / .191 / 5.88 | 25.64 / .196 / 3.98 |
| hard | 23.40 / .252 / 7.59 | 24.08 / .232 / 6.00 | 24.77 / .243 / 4.50 |
| unseen | 22.75 / .347 / 5.76 | 22.69 / .329 / 5.86 | 23.31 / .341 / 4.48 |

When RDG was designed we already knew that the fine-tuned Real-ESRGAN had the best LPIPS on validation 1 (frames 40–47), but no
parameter was tuned on that data.

## Validation data (never evaluated before)

- All 30 REDS `val_sharp` clips (000–029), frames 80–87 (8 frames), bottom-left crop 640×336 (rows 384–719, columns 0–639). Validation 1
  used frames 40–47 and a centre crop (rows 192–527, columns 320–959): the crops partly overlap in space but are 40 frames (about 1.7 s)
  apart in time, and the content changes with camera motion.
- Degradations: mild, hard and unseen from `make_degraded_lr.py`, unchanged. The random seed of each clip is determined by
  "clip-level", so the noise sequence is the same as in validation 1 but is applied to different content.
- **Leakage:** the official EDVR-REDS pre-training includes REDS val, so the fine-tuned EDVR (the restoration step of RDG) has seen this
  content; Real-ESRGAN and STAR have not. We measured this leakage at about 0.2 dB for EDVR. It favours RDG and must accompany any
  conclusion; a leakage-free test needs HR video ground truth outside REDS, which we did not have here (validation 3 addresses this).

## Baselines

Official EDVR-REDS, fine-tuned EDVR, official Real-ESRGAN, fine-tuned Real-ESRGAN, official STAR (ICCV 2025, seed 666), STAR + LoRA C
(seed 666).

## Metrics

RGB PSNR, LPIPS (AlexNet) and warping error (`eval_frames.py --temporal-extra`), averaged per clip and then over the 30 clips; FID is
reported only.

## Pass criteria

**H1 (main; passes only if all 9 comparisons hold):** at each of mild, hard and unseen, RDG-C-T compared with the fine-tuned
Real-ESRGAN has

1. a higher mean PSNR, and a higher PSNR on at least 20/30 clips;
2. a lower mean warping error, and a lower warping error on at least 20/30 clips;
3. a mean LPIPS no higher than the baseline's + 0.005 (non-inferiority margin fixed in advance).

**Secondary hypotheses (do not affect H1):**

- H2: RDG-C has a lower mean LPIPS than the fine-tuned Real-ESRGAN at all three levels, and lower LPIPS on at least 20/30 clips
  (one-sided sign test, p < 0.05).
- H3: RDG-C has a lower mean LPIPS than RDG at all three levels (cascade training helps).
- H4: RDG-C-T has a higher PSNR and a lower LPIPS than official STAR at all three levels (means).

The verdict is computed mechanically by `val_verdict2.py`.

## Scope of claims

The claims hold or fail only against the strongest baselines we can run with the same training data (the matched fine-tuned
Real-ESRGAN; the official STAR weights), subject to the leakage above. This is not a state-of-the-art comparison on a public benchmark.

**Outcome:** all four hypotheses held.
