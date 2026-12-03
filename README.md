<div align="center">

# Stably Wrong

### Temporal Filtering Stabilises Hallucination in Generative Video Super-Resolution

**Guofu Tang · Jiaxing Lai** — The Hong Kong University of Science and Technology (Guangzhou)

[![Project page](https://img.shields.io/badge/project-page-2f6fde.svg)](https://planck234.github.io/stably-wrong/)
[![Paper](https://img.shields.io/badge/paper-PDF-b31b1b.svg)](texflux/paper/main.pdf)
[![Pre-registered](https://img.shields.io/badge/validation-pre--registered-0a7bbb.svg)](texflux/preregistration/)
[![Lean 4](https://img.shields.io/badge/proofs-Lean%204-6f42c1.svg)](formal/)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)

**[Project page](https://planck234.github.io/stably-wrong/)** — animated comparison, interactive lab, experiment explorer, Lean proof browser

<img src="texflux/figures/fig_teaser.png" width="52%">

*Scene 120. The per-frame generator paints rock-like texture onto the people; the recursive filter removes the flicker and keeps
that texture. Above 0.25 cycles/pixel the generator reproduces 3–5 % of the true texture.*

</div>

---

## The story in one paragraph

Generative super-resolution invents fine texture, and applied frame by frame to video it flickers. The cheapest remedy is a
flow-guided recursive filter: warp the previous output along the motion and blend it with the new frame. It needs no training, works
with any generator, and frame-difference metrics such as the warp error reward it. We show that what it stabilises is largely
hallucination. Beyond the input's resolution limit the generated texture is almost unrelated to the true texture; part of it changes
from frame to frame and part of it persists; the filter averages away the first and keeps the second. The result is a video that is
**stable, and wrong** — and in the band the degradation erases, no filter that sees only the video can tell invented texture from true
texture.

<p align="center"><img src="texflux/figures/fig_pipeline.png" width="100%"></p>

## Findings

| | Finding | Evidence |
|:-:|---|---|
| **Main finding** | **Stable hallucination.** Above the input's Nyquist frequency, generated texture reproduces almost none of the true texture, on three generators and 60 real scenes. Only part of it persists from frame to frame; the filter keeps that part. A transport that keeps more texture keeps more of it: better LPIPS, lower PSNR, lower agreement with the true texture, higher temporal error against the truth. | **γ < 0.5 in 418 / 420** real clips; wrong texture **11–46 %** as persistent as real texture before filtering; predicted costs in **59–60 / 60** unseen scenes |
| **Two mechanisms** | **Dissipation and correlated averaging.** Re-interpolation blurs coherent texture, true and invented alike; averaging removes flicker, but generated texture is correlated in time, so far less than an i.i.d. model predicts. An AR(1) law fitted on earlier frames predicts the energy kept on later frames. | out-of-sample error **3.0 %** (AR(1)) vs. **41 %** (i.i.d.) |
| **One limit** | **No observation-only filter can separate them.** Filtering helps fidelity most where the texture is invented, but that is the band every frame's degradation erases or attenuates below the noise; a two-point bound shows the observations cannot tell truth from hallucination there. | ideal per-frequency headroom **≈ 0.9 dB**; observation-only rule gains **nothing** |

Along the way: OpenCV's cubic and Lanczos-4 warps have **zero order of accuracy** under repeated warping (a first-moment defect of
their kernels), and DGAF-VSR's upsampled-grid warp is a two-tap interpolator that trades blur for misregistration.

**The lesson for evaluation:** a temporal metric that compares a video with itself rewards repeating the same wrong texture. Report
temporal quality together with a measure of truth — the ground-truth-relative temporal error and, per band, the share of true texture.

## Results at a glance

<p align="center"><img src="texflux/figures/fig_qualitative_main.png" width="100%"></p>

**Sharper transports keep more of the generator's texture, and that texture is not the truth's** (scene 192, hard degradation,
*a* = 0.8). They keep 25–30 % of the true high-band energy instead of 18 %, while the correlation with the true high band falls from
0.072 to 0.058–0.065.

**Pre-registered main validation** — a sharper transport (limited BFECC) vs. bilinear at equal warp error, 60 scenes never used
before (threshold ≥ 37/60):

| Hypothesis | Generator, level | Wins | Holm *p* | Mean effect | *d*<sub>z</sub> |
|---|---|:-:|:-:|:-:|:-:|
| H1 LPIPS ↓ | ours, mild / hard / unseen | **60 / 59 / 60** | ≤ 10⁻¹⁶ | .0087 / .0073 / .0055 | 2.7–3.5 |
| H2 PSNR cost *(predicted)* | ours, all levels | 59–60 | ≤ 10⁻¹⁶ | 0.055–0.068 dB | 2.0–3.1 |
| H3 agreement with truth ↓ *(predicted)* | ours, all levels | 59–60 | ≤ 10⁻¹⁶ | .0045–.0050 | 2.9–3.5 |
| H4 LPIPS ↓ | fine-tuned Real-ESRGAN | 57–58 | ≤ 10⁻¹⁴ | .0060–.0075 | 2.6–3.4 |
| H5 LPIPS ↓ | **official** Real-ESRGAN | 58 | ≤ 10⁻¹⁵ | .0052–.0058 | 2.4–2.8 |

The effects are consistent in sign and small in size; the sharper transport is a probe of the mechanism, not a proposed method.

<p align="center"><img src="texflux/figures/fig_frontier.png" width="100%"></p>

**Under an independent flow (RAFT on the ground truth), transports that keep more texture lower LPIPS and cost PSNR and temporal
truthfulness**; no filtering (star) is worst on the ground-truth-relative temporal error.

<p align="center"><img src="texflux/figures/fig_theory_checks.png" width="100%"></p>

**The closed forms hold on 400 frames of official Real-ESRGAN output**: coherent gain (a), kept flicker under the AR(1) and i.i.d.
laws (b), and transport error at fixed CFL, where OpenCV's cubic and Lanczos-4 do not converge (c).

### Scope

Per-frame generators of the Real-ESRGAN family followed by a post-hoc filter, on REDS with synthetic degradations; clips of at most 100
frames; no user study. The main finding was measured after the data existed; the transport comparisons and the theory checks were
pre-registered. Diffusion VSR with temporal layers is outside this setting — appending a recursion to DGAF-VSR lowers its warp error
(5.00 → 3.20) but raises LPIPS (0.095 → 0.114) — and whether its texture is also stably wrong is the most important open question.

---

## Repository

```text
stably-wrong/
├── texflux/              the study (TexFlux was its working name)
│   ├── eptp/             transports: plain / BFECC / MacCormack × bilinear / cubic / Lanczos, limiters, OGWM
│   ├── experiments/      mechanism and theory checks, validations, independent evaluation, DGAF-VSR, cost
│   ├── preregistration/  plans and mechanical verdict scripts
│   ├── results/          every number in the paper, as JSON
│   ├── tools/            figure and table scripts (shared style: paperstyle.py; overview figure in TikZ)
│   ├── figures/          paper figures (PDF + PNG)
│   └── paper/            LaTeX source and PDF
├── formal/               Lean 4 / Mathlib proofs of every proposition (103 theorems)
├── website/              the project page (static, tested, every quoted number checked against the result files)
├── generative_vsr/       where the study started: STAR + temporal LoRA, the restore–generate–stabilise pipeline, validations 1–4
├── vsr_reproduction/     self-written EDVR / TecoGAN reproduction (learning study)
└── baselines/            self-written bicubic / Lanczos / temporal / EDSR baselines (learning study)
```

`baselines/` and `vsr_reproduction/` are reproductions we wrote to learn the problem before the research began. Network definitions
follow the original authors' designs and keep their licences (`LICENSE-EDSR`, `LICENSE-BasicSR`); no weights are included.

## Verifying the proofs

```bash
cd formal
lake exe cache get        # Mathlib binary cache
lake build                # checks every theorem (low memory: build one module at a time, e.g. lake build TexFlux.Interp)
lake env lean Audit.lean  # prints the axioms each theorem depends on: only propext, Classical.choice, Quot.sound
```

## Reproducing the experiments

**Environment.** Python ≥ 3.11 with PyTorch, OpenCV, NumPy, scikit-image, lpips, torchmetrics, PyAV (plus `DISTS_pytorch` and
torchvision RAFT weights for the independent evaluation). **Data.** REDS (`train_sharp`, `val_sharp`) from the dataset authors.
**Weights.** Official Real-ESRGAN x4plus, EDVR and DGAF-VSR weights from their authors; the fine-tuned checkpoints are produced by
`generative_vsr/finetune_baseline.py`.

| Experiment (paper name) | Command |
|---|---|
| Stable hallucination: γ and persistence π (CPU) | `python texflux/experiments/compare/beta_real.py VAL6 OUT.json` → `python texflux/tools/beta_table.py OUT.json TABLE.tex` |
| Steady-state test | `python texflux/experiments/longseq/steady_state.py ...` |
| Correlated averaging, out-of-sample prediction | `python texflux/experiments/longseq/ar1_check.py ...`, `oos_check.py ...` |
| Transport convergence, kernel moments | `python texflux/experiments/theory_checks/convergence_order.py OUT.json`, `moments.py` |
| Benefit test | `python texflux/experiments/longseq/benefit_check.py ...` |
| Main validation | `extract_val6.py train_sharp.zip VAL6` → `bash run_val6.sh VAL6 RESULTS` → `python texflux/preregistration/val_verdict6.py RESULTS` |
| Independent-flow evaluation | `python texflux/experiments/compare/indep_eval.py ...` → `indep_analyse.py` |
| Statistics (sign tests, Holm, effect sizes) | `python texflux/experiments/stats/hypothesis_stats.py texflux/results OUT.json` |
| Figures | `python texflux/tools/fig_texflux.py texflux/results texflux/figures`; `make_teaser.py`, `make_pipeline.py`, `make_qualitative.py`, `make_transport_demo.py` |

The paper's appendix maps the experiment names to the code identifiers (E6, val6, …). Details: [`texflux/README.md`](texflux/README.md).

## Citation

```bibtex
@misc{tang2026stablywrong,
  title  = {Stably Wrong: Temporal Filtering Stabilises Hallucination in Generative Video Super-Resolution},
  author = {Tang, Guofu and Lai, Jiaxing},
  year   = {2026},
  url    = {https://github.com/PLANCK234/stably-wrong}
}
```

## License

Code, proofs and documentation: [MIT](LICENSE). Network definitions derived from EDSR and BasicSR keep their original licences
([`baselines/LICENSE-EDSR`](baselines/LICENSE-EDSR), [`vsr_reproduction/LICENSE-BasicSR`](vsr_reproduction/LICENSE-BasicSR)).
REDS, STAR, Real-ESRGAN, EDVR and DGAF-VSR are the work of their authors and are not redistributed here.
