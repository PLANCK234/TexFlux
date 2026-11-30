# Pre-registered validation 3: leakage-free RDG, two training seeds

Written before training and inference (2026-11-27). The SHA-256 of the original plan was recorded beforehand (archived, not part of
this release); the plan was not changed afterwards.

## Questions

RDG passed every pre-registered hypothesis in validation 2, with two caveats:

1. **Leakage.** RDG's restorer (the fine-tuned EDVR) starts from the official EDVR-REDS weights, whose pre-training includes REDS val;
   the Real-ESRGAN baseline has not seen it. Part of RDG's advantage could come from a restorer that "remembers" the validation set.
2. **A single seed.** The generator was trained only once.

This round uses a restorer that has never seen REDS and trains both generators with two seeds.

## Method (fully determined by the recipe, fixed in advance, nothing selected on data)

- **Leakage-free restorer, fine-tuned EDVR-V:** `finetune_baseline.py --arch edvr`, initialised from the official **EDVR-L Vimeo90K**
  weights (`EDVR_L_x4_SR_Vimeo90K_official-162b54e4.pth`, 7-frame window, trained only on Vimeo90K). Everything else as for the
  fine-tuned EDVR: the same 15 REDS-sample training clips, the same online degradation, 5000 steps, EMA 0.999, seed 0. Output
  `ft_edvr_v.pt`.
- **Generators, seed s ∈ {0, 1}:**
  - Baseline, fine-tuned Real-ESRGAN: seed 0 is the existing `ft_rrdb.pt`; seed 1 is the newly trained `ft_rrdb_s1.pt` (same command,
    only `--seed 1`).
  - RDG-CV: `--arch rrdb --cascade ft_edvr_v.pt --seed s`, output `ft_rdgv_s{s}.pt`. Same recipe as RDG-C in validation 2 with the new
    restorer.
- **RDG-CV-T:** low band from the EDVR-V restoration, band above σ = 4 from RDG-CV, gain 1.25, recursive propagation a = 0.5. Parameters
  frozen from validation 2, not re-selected. Implementation: `eval_frames.py --fuse rdgcvt=ftedvrv,rdgcv,4,1.25,0.5`.
- The only check allowed after training: finite weights and no NaN in the training log.

## Validation data (never used before)

- All 30 REDS `val_sharp` clips, frames 0–7, top-right crop 640×336 (rows 0–335, columns 640–1279). Partly overlaps validation 1
  (frames 40–47, centre) in space (rows 192–335, columns 640–959), does not overlap validation 2 (frames 80–87, bottom-left), and differs
  from both in time.
- Degradations: mild, hard and unseen, unchanged (the per-clip noise seed is determined by "clip-level", as before, on different content).
- Leakage: EDVR-V, Real-ESRGAN and STAR have not seen REDS val. The official EDVR-REDS and models initialised from it (RDG-C of
  validation 2) have; they are reported for reference only.

## Baselines and references

Fine-tuned Real-ESRGAN (seeds 0 and 1), official STAR (seed 666), official Real-ESRGAN, official EDVR-REDS, fine-tuned EDVR (REDS
initialisation, leaky), RDG-C and RDG-C-T from validation 2 (leaky, used to estimate the effect of leakage), and the fine-tuned EDVR-V
(the leakage-free restorer itself).

## Metrics

RGB PSNR, LPIPS (AlexNet) and warping error (`eval_frames.py --temporal-extra`), averaged per clip and then over the 30 clips; FID is
reported only.

## Pass criteria

**H1 (main; passes only if all 18 comparisons hold):** for each seed s ∈ {0, 1} and each level (mild, hard, unseen), RDG-CV-T (seed s)
compared with the fine-tuned Real-ESRGAN (seed s) has

1. a higher mean PSNR, and a higher PSNR on at least 20/30 clips;
2. a lower mean warping error, and a lower warping error on at least 20/30 clips;
3. a mean LPIPS no higher than the baseline's + 0.005.

**Secondary hypotheses (do not affect H1):**

- H2: for each seed and level, RDG-CV has a lower mean LPIPS than the fine-tuned Real-ESRGAN (same seed), with lower LPIPS on at least
  20/30 clips, one-sided sign test p < 0.05 (passes only if all 6 hold).
- H3: at each level, RDG-CV-T (seed 0) has a higher PSNR and a lower LPIPS than official STAR.
- H4 (exploratory, no predicted direction): the effect of leakage, i.e. the difference between the leaky RDG-C and the leakage-free
  RDG-CV (seed 0), and between the fine-tuned EDVR and the fine-tuned EDVR-V.

The verdict is computed mechanically by `val_verdict3.py`.

## Scope

Only against the strongest baselines we can run; not a state-of-the-art comparison on a public benchmark. REDS is the only data with HR
video ground truth used here; all three rounds come from different frame ranges of REDS val.

**Outcome:** H1 held (18/18); H2 failed (4/6, unseen not consistent per clip); H3 held. The leakage effect was negligible.
