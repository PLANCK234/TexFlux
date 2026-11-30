# Pre-registered validation 6 (scaling): new scenes, 60 clips, three generators, texture truthfulness

Written before any validation-6 data (extraction, cropping, inference, metrics) existed, 2026-11-29.

- REDS `train_sharp.zip` was downloading; **no frame had been extracted or read**.
- This plan, `val_verdict6.py`, `../experiments/benchmark/{extract_val6.py,run_val6.sh,stream_eval.py,sweep.py,frontier.py}`,
  `../eptp/eptp.py` and the four checkpoints (including the official Real-ESRGAN) were hashed (SHA-256) beforehand; the hash file is
  archived and not part of this release. None of these files changed afterwards.

## 1. Why a sixth round

All five hypotheses of validation 5 held, but with limitations that call for new data:

- 30 clips of 16 frames, from the same scenes as the earlier rounds;
- the second generator reached only 21/30 at hard;
- texture truthfulness had only an exploratory result, on already-used data.

## 2. Findings between validation 5 and this round (all on used data or synthetic, used to write the predictions)

1. **The better transport costs PSNR** (validation 5, H2, 30/30 clips).
2. **Sharpening control:** sharpening does not reproduce the gain of B; at equal warp B is better on 30/30 clips (post-hoc control).
3. **Texture truthfulness (exploratory):** B increases both the energy aligned with the ground truth, $E_c$, and the remaining energy,
   $E_h$, but $E_h$ more; correlation with the ground truth falls (rises on 0/30 clips).
4. **Long propagation on real flow:** no drift over 1000 steps; unlimited BFECC overshoots by 6–12 grey levels, the limited version by 0.
5. **The main scheme becomes B** (bilinear BFECC + limiter), because:
   - in validation 5 it bought the most LPIPS per dB of PSNR (mean over the three levels, post-hoc observation);
   - it had the lowest "non-ground-truth / ground-truth" texture ratio among the transports;
   - it is guaranteed bounded in $\ell^\infty$.

   BC and CE are reported only.

## 3. Data

- **Source:** official REDS `train_sharp` (CC BY 4.0, Hugging Face `snah/REDS`).
- **Clips:** 021, 024, …, 198 (every third clip starting at 021, 60 clips), all **training-set scenes we never used**:
  - our training used REDS-sample, 15 clips from 000–019;
  - validations 1–5 used the 30 REDS val scenes, disjoint from train;
  - the development set REDS4 is train 000/011/015/020, none of them among these 60.
- **Frames and crop:** frames 0–49 (50 frames), centre 640×336 (rows 192–527, columns 320–959), read directly from the zip by
  `extract_val6.py`.
- **Degradations:** mild, hard, unseen (`make_degraded_lr.py`, seeds determined by clip name and level).
- **Only allowed checks:** 60 clips, 50 frames each, size 336×640.

## 4. Method and configurations (frozen)

| Input | Levels | Configurations (each at a ∈ {0.4, 0.6, 0.8}) |
|---|---|---|
| rdg: RDG-CV-T (EDVR-V → re-sampling → `ft_rdgv_s0` → fusion) | mild, hard, unseen | L (bilinear plain), B (bilinear BFECC + limiter), BC (cubic BFECC + limiter), CE (cubic + energy correction 1.3) |
| rrdb: matched fine-tuned Real-ESRGAN (`ft_rrdb.pt`), raw output | mild, hard | L, B |
| resrgan: **official Real-ESRGAN x4plus** (never trained on our degradations; an "external" generator) | mild, hard | L, B |

- Propagation with `eptp.py`, DIS flow estimated on the input frames, forward–backward occlusion check.
- Evaluation with `stream_eval.py`: metrics identical to `eval_frames.py` (checked, difference 0), plus the texture decomposition.

## 5. Metrics and statistics

- **Difference at equal warp:** per clip, the points of L and X at the three values of a are linearly interpolated in warp and the
  difference is averaged over the overlapping warp range (`frontier.gain`); no overlap counts as a non-win.
- **Decision:** count clips; **≥ 37/60** holds (one-sided sign test p ≈ 0.046). Means and bootstrap 95% intervals are also reported.
- **Texture metrics** (normalised by the ground-truth high-frequency energy, σ ∈ {1.5, 4}):
  - $\rho_\sigma$: correlation between output and ground-truth high frequencies;
  - $E_c$: energy along the ground-truth high-frequency direction;
  - $E_h$: the remaining energy.

## 6. Hypotheses (decided mechanically by `val_verdict6.py`)

| ID | Statement | Holds if |
|---|---|---|
| **H1 (main)** | On rdg input, B has lower LPIPS than L at equal warp | ≥ 37/60 at every level |
| H2 (predicted cost) | On rdg input, B has lower PSNR than L at equal warp | ≥ 37/60 at every level |
| H3 (predicted negative result) | On rdg input, B has **lower correlation** with the ground-truth high frequencies (σ = 4) at equal warp, i.e. texture truthfulness does **not** improve | ≥ 37/60 at every level |
| H4 | On fine-tuned Real-ESRGAN input, B has lower LPIPS than L | ≥ 37/60 at mild and at hard |
| H5 | On official Real-ESRGAN input, B has lower LPIPS than L | ≥ 37/60 at mild and at hard |

Reported only: LPIPS, PSNR, $E_c$, $E_h$ and $\rho$ of BC and CE relative to L.

## 7. Interpretation rules (fixed in advance)

- **H1, H4, H5 hold:** "BFECC improves the LPIPS–warp frontier" generalises to new scenes and three generators, including an official
  model that has never seen our degradations.
- **H1 holds, H4 or H5 fails:** the conclusion is restricted to the generators where it holds.
- **H3 holds:** confirms that "the retained texture is mostly not ground-truth texture". The paper must state texture truthfulness as a
  limitation and must not describe the LPIPS gain as "more truthful".
- **H3 fails:** correlation does not fall, contradicting the exploratory result; reported as such and analysed (these clips may have less
  motion, hence less misalignment).
- **H1 fails:** validation 5 does not generalise; stop and analyse.

## 8. Resources

Local RTX 5060 (8 GB) and CPU, data on a local disk. Estimated time: inference about 1 hour; streaming evaluation about 180 000
(configuration × frame) × 0.15 s, about 7–8 hours. No server.

**Outcome:** all five hypotheses held — H1 60/59/60, H2 59/60/60, H3 59/60/60 of 60; H4 58/57; H5 58/58.
