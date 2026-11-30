# Generative VSR: STAR, temporal LoRA and the RDG pipeline

The generative VSR work that TexFlux grew out of. We start from the STAR diffusion prior (ICCV 2025), add temporal LoRA adapters and
frequency-aware fusion, build matched-degradation controls, and arrive at **RDG** (restore → re-sample → generate) and its recursive
stabiliser **RDG-S**. That stabiliser removed flicker and, visibly, texture — the question TexFlux then studies.

## Findings

- **Matched controls change the story.** With baselines fine-tuned on the *same* degradations and clips, EDVR wins PSNR and
  Real-ESRGAN wins LPIPS; STAR + LoRA keeps only a much better warp error, and the band-fusion gain of STAR over EDVR shrinks from
  0.3 dB to 0.02–0.06 dB. LPIPS can be gamed: EDVR plus white noise (σ = 3) reaches 0.151, better than every STAR fusion.
- **The temporal loss in the LoRA adapter had no measurable effect** (λ = 0 vs. λ = 1 vs. λ = 10).
- **RDG beats the matched GAN on fidelity and stability** with no LPIPS loss, also with a leakage-free restorer and two training seeds
  (validation 3: 18/18 comparisons).
- **RDG-S beats STAR + LoRA on all three metrics at mild degradation** (PSNR / LPIPS / warp 27.09 / 0.275 / 2.93 vs.
  26.13 / 0.330 / 4.10), but not at hard (warp error tied).

### Pre-registered validations

Each plan was fixed (and hashed) before its data existed; verdicts are computed by the `val_verdict*.py` scripts. All rounds use 30
REDS val clips, three degradations (mild, hard, unseen) and disjoint frame ranges.

| Round | Question | Plan | Outcome |
|---|---|---|---|
| 1 | Gated transfer of multi-sample diffusion detail beats the matched regression model on all metrics | [VALIDATION_PLAN.md](VALIDATION_PLAN.md) | H1 **failed** (7/9); H2, H3 held |
| 2 | RDG-C-T beats the matched Real-ESRGAN on PSNR and warp error with no LPIPS loss | [VALIDATION_PLAN_2.md](VALIDATION_PLAN_2.md) | all four hypotheses **held** |
| 3 | The same with a leakage-free restorer and two seeds | [VALIDATION_PLAN_3.md](VALIDATION_PLAN_3.md) | H1 **held** (18/18); H2 failed (4/6); H3 held |
| 4 | RDG-S beats STAR + LoRA C on all three metrics | [VALIDATION_PLAN_4.md](VALIDATION_PLAN_4.md) | H1 **failed** (10/12, hard warp tied); H2 8/9; H3 6/6 |
| — | RDG on self-recorded phone clips (no ground truth) | [WILD_RDG_PREDICTION.md](WILD_RDG_PREDICTION.md) | P2, P3 held; P1 failed at night |

Tables: [`metrics/tables.md`](metrics/tables.md). Figures: [`figures/`](figures/) (`rdg_val2.png`, `rdg_val3.png`, `rdg_val4.png`,
matched controls, band coherence).

## Files

| File | Role |
|---|---|
| `star_lib.py`, `star_run.py`, `text_embed.py`, `star_sanity.py` | Official STAR network, sampler and VAE with strict weight loading; resumable inference with LoRA; text embeddings; port checks |
| `lora.py`, `train_lora.py` | Temporal-attention LoRA and its training |
| `fuse.py`, `bandfuse.py`, `band_analysis.py`, `band_transfer.py` | Frequency fusion, flow-guided temporal filtering, per-band analysis and optimal fusion |
| `make_degraded_lr.py`, `phone_degrade.py`, `redegrade.py` | Realistic degradation simulator (mild, hard, unseen); simulated phone pipeline; RDG re-sampling step |
| `finetune_baseline.py`, `realesrgan_run.py` | Matched controls: EDVR / Real-ESRGAN fine-tuned on the same online degradations (`--cascade` trains the RDG generator); Real-ESRGAN inference |
| `sample_mean.py`, `gated_fuse.py`, `seed_probe.py`, `calibration_probe.py` | Multi-sample averaging, disagreement-gated detail transfer, sample-disagreement diagnostics |
| `fuse_dir.py`, `stabilize.py`, `kalman_fuse.py` | RDG-C-T fusion to disk; whole-frame recursive filtering (RDG-S = `stabilize.py --a 0.4`) |
| `eval_frames.py`, `eval_wild.py` | Full-reference evaluation of frame folders and fusions; no-reference evaluation (sharpness, warp error, LR consistency) |
| `val_verdict.py` … `val_verdict4.py` | Mechanical verdicts of validations 1–4 |
| `summarize.py`, `make_figures.py` | Tables and figures from raw JSON in `local_results/` |

## Setup

STAR code comes from the official repository with its light-degradation weights (plus the SVD temporal VAE; the OpenCLIP ViT-H text
tower is only needed once, to compute text embeddings). Frame height must be 64n − 48 and width a multiple of 64.

```bash
export STAR_ROOT=/path/to/STAR PYTHONPATH=/path/to/star_deps
W=/path/to/star_weights; D=/path/to/REDS
S="--weights $W/light_deg_fp16.pt --vae-dir $W --embeds $W/star_text_embeds.npz"
TR="002 003 004 005 006 007 008 009 012 013 014 016 017 018 019"   # 15 training clips
```

## Reproducing the main pipeline

```bash
# STAR and STAR + temporal LoRA
python star_run.py --lr-root LR --clips 000 011 015 --out-root OUT/star $S --chunk 16
python train_lora.py --gt-root $D/train_sample_sharp --lr-root $D/train_sample_bicubic --clips $TR $S \
  --out lora_c.pt --steps 500 --frames 8 --degrade --lambda-temporal 1

# matched controls (same online degradations, same 15 clips, 5000 steps, EMA 0.999)
python finetune_baseline.py --arch edvr --gt-root TRAIN --clips $TR --weights EDVR_L_x4_SR_Vimeo90K_official-162b54e4.pth \
  --cache train.npy --steps 5000 --out ft_edvr_v.pt
python finetune_baseline.py --arch rrdb --gt-root TRAIN --clips $TR --weights RealESRGAN_x4plus.pth \
  --disc RealESRGAN_x4plus_netD.pth --vgg vgg19-dcbb9e9d.pth --cache train.npy --steps 5000 --out ft_rrdb.pt

# RDG generator: trained on restored-then-re-sampled inputs
python finetune_baseline.py --arch rrdb ... --cascade ft_edvr_v.pt --seed 0 --out ft_rdgv_s0.pt

# RDG inference: restore -> re-sample -> generate -> fuse -> stabilise
python make_degraded_lr.py --gt-root GT --clips ... --level hard --out-root LR_hard
python finetune_baseline.py --infer ft_edvr_v.pt --lr-root LR_hard --clips ... --out R
python redegrade.py --hr-root R --clips ... --out-root RLR
python finetune_baseline.py --infer ft_rdgv_s0.pt --lr-root RLR --clips ... --out G
python fuse_dir.py --struct-root R --detail-root G --clips ... --out-root RDGCVT        # RDG-CV-T
python stabilize.py --in-root RDGCVT --clips ... --a 0.4 --out-root RDGS                # RDG-S

# evaluation and verdicts
python eval_frames.py --name val4_hard --gt-root GT --clips ... --temporal-extra --no-fid --method rdgs=RDGS ... --out val4_hard.json
python val_verdict4.py --raw local_results/raw --out local_results/raw/val4_verdict.json
```

The checkpoints `ft_edvr_v.pt`, `ft_rdgv_s0.pt` and `ft_rrdb.pt` produced here are the inputs of the TexFlux validations.
No weights, frames or phone videos are distributed.
