# texflux/ — the study behind *Stably Wrong*

Flow-guided recursive filtering removes the flicker of generative video super-resolution and much of its texture with it. This
directory holds everything behind the paper: the transports, the experiments, every result as JSON, the figures and the LaTeX source.
The proofs live in [`../formal/`](../formal/).

**Paper:** [`paper/main.pdf`](paper/main.pdf) — *Stably Wrong: Temporal Filtering Stabilises Hallucination in Generative Video
Super-Resolution* (ICCV format). The paper names experiments by their question; the IDs below are the code's (paper App. A maps them).

## Experiments and where their results are

| ID | Question | Status | Script | Result |
|---|---|---|---|---|
| E1–E5 | Mechanism on controlled sequences: dissipation, incoherent averaging, energy correction, flow error | exploratory | `experiments/synthetic/synth.py` | `results/synthetic/` |
| E6 (steady-state test) | Does a real generator's steady state follow the closed forms? | pre-registered | `experiments/longseq/steady_state.py` | `results/longseq/E6*.json` |
| E6b (correlated averaging) | Does a correlated (AR(1)) texture model explain the residual? | pre-registered, **pass** | `experiments/longseq/ar1_check.py` | `results/longseq/E6b_*.json` |
| E7 / E7b (transport convergence) | Order of accuracy of each transport; kernel moment defects | confirmatory check | `experiments/theory_checks/convergence_order.py`, `moments.py` | `results/theory/` |
| E8 (benefit test) | Local benefit criterion and the headroom of ideal control | post hoc | `experiments/longseq/benefit_check.py` | `results/longseq/E8_benefit.json` |
| E9 (out-of-sample prediction) | Out-of-sample prediction of kept energy and temporal error | post hoc | `experiments/longseq/oos_check.py` | `results/longseq/E9_oos.json` |
| Val. 5 (pilot validation) | Transports on real generative VSR, 30 scenes, 2 generators | pre-registered, **pass** | `experiments/benchmark/run_val5.sh` | `results/val5/` |
| Val. 6 (main validation) | Scaling: 60 unseen scenes, 3 degradations, 3 generators, texture truthfulness | pre-registered, **pass** | `experiments/benchmark/run_val6.sh` | `results/val6/` |
| Indep. | RAFT-flow warp error, DISTS, ground-truth temporal error, more transports; why a sharper transport raises the temporal error against the truth | post hoc | `experiments/compare/indep_eval.py`, `etemp_analyse.py` | `results/indep/` |
| γ, π (main finding) | Stable hallucination on real video: per-band share γ of the true texture reproduced (the JSON stores β = γ − 1), persistence along ground-truth flow (420 clips, CPU) | post hoc | `experiments/compare/beta_real.py`, `tools/beta_table.py` | `results/indep/beta_real.json` |
| DGAF | Operator comparison with OGWM; plug-in on DGAF-VSR (REDS4) | post hoc | `experiments/compare/` | `results/compare/` |
| Stats | Exact sign tests, Holm correction, effect sizes | — | `experiments/stats/hypothesis_stats.py` | `results/stats/` |
| Cost | Time, memory, FLOPs on one RTX A6000 | — | `experiments/cost/` | `results/cost/` |

Plans and verdict scripts of the pre-registered tests are in [`preregistration/`](preregistration/); each plan ends with its outcome,
including the predictions that failed (E6 P2 and the first half of P4).

## Code map

| Path | Role |
|---|---|
| `eptp/eptp.py` | Propagation operator: plain / BFECC transport × bilinear / cubic / Lanczos interpolation, optional limiter and energy correction. Plain bilinear is pixel-identical to `generative_vsr/stabilize.py` (RDG-S). |
| `eptp/transports_ext.py` | DGAF-VSR's OGWM as a transport (coordinate-correct version) and its closed-form weight $\lambda(r)$ |
| `eptp/transports_more.py` | Limited MacCormack, limited Lanczos, adaptive BFECC, boundary-consistent limiter |
| `experiments/benchmark/` | Frame extraction, sweeps over (scheme, a), streaming evaluation, equal-warp frontier comparison |
| `experiments/longseq/` | Long-sequence experiments E6, E6b, E8, E9 on exact Fourier translation |
| `experiments/theory_checks/` | E7 order of accuracy, E7b kernel moments, unit test of DGAF-VSR's `flow_warp` convention |
| `experiments/compare/` | Independent evaluation, DGAF-VSR plug-in, operator comparison |
| `preregistration/val_verdict{5,6}.py`, `e6*_verdict.py` | Mechanical verdicts |
| `tools/fig_texflux.py`, `tools/make_qualitative.py` | Paper figures |

The pipeline modules it depends on (flow, occlusion check, degradation simulator, inference, metrics) are in `../generative_vsr/`,
`../vsr_reproduction/` and `../baselines/`.

## Reproducing

```bash
# mechanism (CPU, ~40 min)
python experiments/synthetic/synth.py results/synthetic --gt FRAME1.png FRAME2.png

# long-sequence experiments: source frame (REDS4 011, frame 0), official Real-ESRGAN x4plus weights, output JSON
python experiments/longseq/steady_state.py SRC.png RealESRGAN_x4plus.pth results/longseq/E6.json
python experiments/longseq/ar1_check.py    SRC.png RealESRGAN_x4plus.pth results/longseq/E6b_ar1.json
python experiments/longseq/benefit_check.py SRC.png RealESRGAN_x4plus.pth results/longseq/E8_benefit.json
python experiments/longseq/oos_check.py    SRC.png RealESRGAN_x4plus.pth results/longseq/E9_oos.json

# validation 6 (REDS train_sharp.zip; ~1 h inference + ~8 h evaluation on an 8 GB GPU)
python experiments/benchmark/extract_val6.py train_sharp.zip VAL6
bash   experiments/benchmark/run_val6.sh VAL6 results/val6
python preregistration/val_verdict6.py results/val6

# statistics and figures
python experiments/stats/hypothesis_stats.py results results/stats/hypothesis_stats.json
python tools/fig_texflux.py results figures

# paper
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

**Not in the repository:** REDS data (obtain from the dataset authors), model weights (official ones from their authors; fine-tuned
checkpoints `ft_edvr_v.pt`, `ft_rdgv_s0.pt`, `ft_rrdb.pt` are trained with `../generative_vsr/finetune_baseline.py`), and video
frames. Path fields such as `gt_root` inside result JSONs are local paths and irrelevant to reproduction.

## Scope

One data source (REDS) with degradations from our own simulator; three CNN/GAN generators and one diffusion system (DGAF-VSR, on the
four REDS4 clips only); natural clips of 16–100 frames; DIS flow inside the filter. "Better" means better than the strongest baselines
we could run, not a benchmark state of the art.
