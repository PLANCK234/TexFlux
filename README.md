<div align="center">

# TexFlux

### Stably Wrong: Temporal Filtering Stabilises Hallucination in Generative Video Super-Resolution

**Project page: [planck234.github.io/TexFlux](https://planck234.github.io/TexFlux/)** · interactive figures, experiment explorer, Lean proof browser

[![Project page](https://img.shields.io/badge/project-page-2f6fde.svg)](https://planck234.github.io/TexFlux/)
[![Paper](https://img.shields.io/badge/paper-PDF-b31b1b.svg)](texflux/paper/main.pdf)
[![Pre-registered](https://img.shields.io/badge/validation-pre--registered-0a7bbb.svg)](texflux/preregistration/)
[![Lean 4](https://img.shields.io/badge/algebra-Lean%204-6f42c1.svg)](formal/)
[![Python](https://img.shields.io/badge/python-3.11%2B-3776ab.svg)](#reproducing-the-experiments)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)

## A video can be *stably wrong*.

**Temporal filtering makes generated video stable, and frame-difference metrics reward it.<br>
What it stabilises is largely hallucination — and where the degradations erase the texture, no filter that sees only the video can tell the difference.**

<img src="texflux/figures/fig_teaser.png" width="55%">

<p><b>Stably wrong</b> (scene 120). The per-frame generator (official Real-ESRGAN) paints rock-like texture onto the people; the
recursive filter removes the flicker and keeps that texture. Above 0.25 cycles/pixel the generator reproduces 3–5 % of the true texture.</p>

<img src="texflux/figures/fig_pipeline.png" width="100%">

<p><b>Overview.</b> (a) A frozen per-frame generator followed by a flow-guided recursive filter: the video becomes stable, which
frame-difference metrics reward, while agreement with the true texture does not improve. (b) Schematic: beyond the input's resolution
limit the generated texture is mostly persistent hallucination plus flicker; dissipation blurs coherent texture, averaging cancels flicker,
and what remains is mostly persistent hallucination. Where the degradation erases the band, no observation-only filter can separate them.</p>

<img src="texflux/figures/fig_budget.png" width="100%">

<p><b>Where the texture goes</b> (400 frames of official Real-ESRGAN output, <i>a</i> = 0.8). Coherent texture is lost to
re-interpolation (<b>transport dissipation</b>); incoherent texture is averaged away (<b>incoherent averaging</b> — this <i>is</i>
the flicker reduction). Bilinear transport dissipates coherent texture, limited BFECC keeps it, and the upsampled-grid warp of
DGAF-VSR (OGWM) keeps the least coherent texture and the most flicker.</p>

</div>

---

## TL;DR

We study the recursion

$$s_t = (1-m_t)\,x_t + m_t\,T_t(s_{t-1}),$$

where $x_t$ is the generator's frame, $T_t$ a flow-guided transport and $m_t\in\{0,a\}$ an occlusion-aware weight.
In motion-compensated Fourier coordinates every transport is a per-frequency response $\hat H = q\,e^{i\varphi}$ and the
filter's steady-state response is

$$R(\omega) = \frac{1-a}{1-a\hat H(\omega)} .$$

The setting is per-frame generators followed by a post-hoc recursive filter — cheap, training-free, and the recursion behind TAA and many video pipelines. Three findings, in order of weight:

| # | Finding | Key number |
|:-:|---|---|
| **Main finding** | **Stable hallucination.** Above the input's Nyquist frequency, generated texture reproduces almost none of the true texture (share γ) on all three generators and 60 real scenes, and only part of it persists from frame to frame; the filter keeps the persistent part, which frame differences cannot see. A transport that keeps more texture keeps more of it: better LPIPS, lower PSNR, lower agreement with the true texture, and a higher temporal error against the truth. | **γ < 0.5 in 418 / 420** real clips; wrong texture **11–46 %** as persistent as real texture before filtering; predicted costs on **59–60 / 60** unseen scenes; excess temporal error vs. lost agreement **r = 0.63 / 0.78** |
| **Two mechanisms** | **Dissipation and correlated averaging.** Re-interpolation blurs coherent texture, true and invented alike; averaging removes the flicker, but generated texture is correlated in time, so it removes far less than an i.i.d. model predicts. An AR(1) law fitted on *earlier* frames predicts the energy kept on *later* frames. | out-of-sample error **3.0%** (AR(1)) vs. **41%** (i.i.d.) |
| **One limit** | **No controller can separate them.** Filtering helps fidelity most where the texture is invented, but that is the band every frame's degradation erases or attenuates below the noise, and a two-point bound shows the observations cannot separate truth from hallucination there. | ideal per-frequency headroom **≈ 0.9 dB**; observation-only rule gains **nothing** |

The effects of the transport on real video are consistent in sign but small (LPIPS 0.005–0.009); a limited BFECC transport is used only as a probe that keeps more texture, not as a proposed method.

Along the way: OpenCV's cubic and Lanczos-4 warps have **zero order of accuracy** (a first-moment defect of their kernels), and
limited **BFECC** gives a second-order, range-bounded transport at **2.4 ms** per 720p frame.

---

## Highlights

<table>
<tr>
<td width="50%" valign="top">

### 📐 Theory you can check

- Closed-form responses for plain, BFECC and OGWM transports, and the joint spatio-temporal response
  $G(\omega,\nu) = (1-a)/(1-a\hat H e^{-i\nu})$.
- BFECC: $\hat B = \hat H\,(3-|\hat H|^2)/2$ never amplifies, keeps phase, and with a min–max limiter obeys a discrete
  maximum principle for **any** flow.
- DGAF-VSR's OGWM is a two-tap interpolator with weight $\mathrm{clip}(4r-1.5,\,0,\,1)$: it trades dissipation for dispersion.
- Moment conditions explain why cubic / Lanczos-4 warps do not converge, and a minimal moment correction fixes them.
- **103 theorems and lemmas in Lean 4 / Mathlib**, standard axioms only, no `sorry`.

</td>
<td width="50%" valign="top">

### 🧪 Experiments that could have failed

- **Pre-registered**: every confirmatory test had its plan and verdict script fixed (and hashed) before the data existed.
  Failed predictions are reported, not hidden.
- **60 unseen REDS scenes × 3 degradations × 3 generators**, including the official Real-ESRGAN, which never saw our degradations.
- **Theory vs. a real generator**: the closed form matches 400 frames to **4 × 10⁻⁴**; the closed-form energy model explains
  **≥ 99.97%** of the output energy.
- **Independent evaluation**: RAFT flow on the ground truth, DISTS, and a ground-truth-relative temporal error — no conclusion
  changes.
- **DGAF-VSR**: reproduced exactly (PSNR 28.17, LPIPS 0.095 on REDS4), then compared operator by operator.

</td>
</tr>
</table>

---

## Results at a glance

**Pre-registered main validation** (`val6` in the code) — limited BFECC vs. bilinear at equal warp error, 60 scenes never used before (threshold ≥ 37/60):

| Hypothesis | Generator, level | Wins | Holm *p* | Mean effect | *d*<sub>z</sub> |
|---|---|:-:|:-:|:-:|:-:|
| H1 LPIPS ↓ | ours, mild / hard / unseen | **60 / 59 / 60** | ≤ 10⁻¹⁶ | .0087 / .0073 / .0055 | 2.7–3.5 |
| H2 PSNR cost *(predicted)* | ours, all levels | 59–60 | ≤ 10⁻¹⁶ | 0.055–0.068 dB | 2.0–3.1 |
| H3 GT correlation ↓ *(predicted)* | ours, all levels | 59–60 | ≤ 10⁻¹⁶ | .0045–.0050 | 2.9–3.5 |
| H4 LPIPS ↓ | fine-tuned Real-ESRGAN | 57–58 | ≤ 10⁻¹⁴ | .0060–.0075 | 2.6–3.4 |
| H5 LPIPS ↓ | **official** Real-ESRGAN | 58 | ≤ 10⁻¹⁵ | .0052–.0058 | 2.4–2.8 |

The LPIPS gain is small in absolute terms but extremely consistent — and it comes with a measurable loss of fidelity, exactly as predicted.

<p align="center"><img src="texflux/figures/fig_theory_checks.png" width="100%"></p>

**The closed forms hold on 400 frames of official Real-ESRGAN output.** (a) Coherent gain |*R*(ω)|: closed form (lines) and
measured (markers). (b) Incoherent energy kept, measured against the i.i.d. and AR(1) laws (*a* = 0.8, the hardest case).
(c) Transport error at fixed CFL number: cubic and Lanczos-4 do not converge.

<p align="center"><img src="texflux/figures/fig_phase.png" width="100%"></p>

**Filtering helps fidelity most in the high bands, where the texture is hallucinated (benefit test).** (a) Sign of the local criterion; markers are the frequency bands of the two controlled
sequences, coloured by the measured optimal weight. (b) Luma PSNR to the ground truth for fixed weights, and for per-frequency weights
chosen with knowledge of *g* and *b* (dashed) or from the observations only (dotted).

<p align="center"><img src="texflux/figures/fig_frontier.png" width="100%"></p>

**Independent evaluation** (20 scenes, hard degradation). LPIPS, PSNR and the ground-truth temporal error against the warp error
under RAFT flow, for *a* ∈ {0.2, …, 0.9}; the star is no propagation.

<p align="center"><img src="texflux/figures/fig_qualitative_main.png" width="100%"></p>

**Sharper transports keep more of the generator's texture, and that texture is not the truth's** (scene 192, hard, *a* = 0.8): crop,
high band and *x*–*t* slice. The sharper transports keep 25–30 % of the true high-band energy instead of 18 %, while the correlation
with the true high band falls from 0.072 to 0.058–0.065. Typical scene 120: [`fig_qualitative_more.png`](texflux/figures/fig_qualitative_more.png).

### What we do **not** claim

- The retained texture is **not** more faithful to the ground truth (H3 was a predicted negative result).
- Post-filtering a model with strong temporal modelling hurts it: on DGAF-VSR any pixel-level recursion lowers warp error
  (5.00 → 3.20) but raises LPIPS (0.095 → 0.114).
- Choosing the best transport per scene gains almost nothing over the best fixed transport.
- One data source (REDS), synthetic degradations, DIS flow inside the filter, natural clips of at most 100 frames, no user study.
  "Better" means better than the strongest baselines we could run, not a benchmark state of the art.

---

## Repository

```text
TexFlux/
├── texflux/              the study
│   ├── eptp/             transports: plain / BFECC / MacCormack × bilinear / cubic / Lanczos, limiters, OGWM
│   ├── experiments/      E1–E9 mechanism & theory checks, validations 5–6, independent evaluation, DGAF-VSR, cost
│   ├── preregistration/  plans and mechanical verdict scripts
│   ├── results/          every number in the paper, as JSON
│   ├── figures/          paper figures (PDF + PNG)
│   └── paper/            LaTeX source and PDF (ICCV format)
├── formal/               Lean 4 / Mathlib proofs of every proposition (103 theorems)
├── generative_vsr/       where the study came from: STAR + temporal LoRA, RDG pipeline, validations 1–4
├── vsr_reproduction/     self-written EDVR / TecoGAN reproduction (learning study)
└── baselines/            self-written bicubic / Lanczos / temporal / EDSR baselines (learning study)
```

| Directory | What it is |
|---|---|
| [`texflux/`](texflux/) | The TexFlux study — code, results, figures and paper. Start here. |
| [`formal/`](formal/) | Machine-checked proofs: `Interp`, `Steady`, `BFECC`, `OGWM`, `Averaging`, `Stability`, `Benefit`, `Limits`. |
| [`generative_vsr/`](generative_vsr/) | The generative VSR work the study grew out of: STAR diffusion prior with temporal LoRA, frequency-aware fusion, the **RDG** pipeline (restore → re-sample → generate) and its recursive stabiliser RDG-S, with four pre-registered validations. |
| [`vsr_reproduction/`](vsr_reproduction/) | Our own re-implementation of EDVR and TecoGAN; EDVR's published REDS4 and Vimeo90K-T numbers are reproduced to 0.01 dB. |
| [`baselines/`](baselines/) | Our own classical and single-frame baselines. |

`baselines/` and `vsr_reproduction/` are self-written reproductions we built to learn the problem before the research began. Network
definitions follow the original authors' designs and keep their licences (`LICENSE-EDSR`, `LICENSE-BasicSR`); no weights are included.

---

## Verifying the proofs

```bash
cd formal
lake exe cache get        # Mathlib binary cache
lake build                # checks every theorem (low memory: build TexFlux.Interp first, then the other modules)
lake env lean Audit.lean  # prints the axioms each theorem depends on
```

## Reproducing the experiments

**Environment.** Python ≥ 3.11 with PyTorch, OpenCV, NumPy, scikit-image, lpips, torchmetrics, PyAV (plus `DISTS_pytorch` and
torchvision RAFT weights for the independent evaluation).
**Data.** REDS (`train_sharp`, `val_sharp`) from the dataset authors.
**Weights.** Official Real-ESRGAN x4plus, EDVR and DGAF-VSR weights from their authors; the fine-tuned checkpoints
(`ft_edvr_v.pt`, `ft_rdgv_s0.pt`, `ft_rrdb.pt`) are produced by `generative_vsr/finetune_baseline.py` (see
[`generative_vsr/README.md`](generative_vsr/README.md)).

| Experiment | Command |
|---|---|
| Mechanism checks, E1–E5 (CPU) | `python texflux/experiments/synthetic/synth.py OUT --gt FRAME1.png FRAME2.png` |
| Steady-state test, E6 | `python texflux/experiments/longseq/steady_state.py ...` |
| Correlated averaging and out-of-sample prediction, E6b / E9 | `python texflux/experiments/longseq/ar1_check.py ...`, `oos_check.py ...` |
| Transport convergence and kernel moments, E7 / E7b | `python texflux/experiments/theory_checks/convergence_order.py OUT.json`, `moments.py` |
| Benefit test, E8 | `python texflux/experiments/longseq/benefit_check.py ...` |
| Main validation, val6 | `extract_val6.py train_sharp.zip VAL6` → `bash run_val6.sh VAL6 RESULTS` → `python texflux/preregistration/val_verdict6.py RESULTS` |
| Independent evaluation | `python texflux/experiments/compare/indep_eval.py ...` → `indep_analyse.py` |
| γ and persistence π on real video | `python texflux/experiments/compare/beta_real.py VAL6 OUT.json` (CPU) → `python texflux/tools/beta_table.py OUT.json TABLE.tex` |
| Teaser, overview (TikZ) and transport figures | `python texflux/tools/make_teaser.py VAL6 FIG_DIR`, `make_pipeline.py VAL6 FIG_DIR` (compiles `figures/src/fig_pipeline.tex`), `make_transport_demo.py website/public/media/patch_120.png FIG_DIR`; all plots share `texflux/tools/paperstyle.py` |
| Statistics (sign tests, Holm, effect sizes) | `python texflux/experiments/stats/hypothesis_stats.py texflux/results OUT.json` |

Details and arguments: [`texflux/README.md`](texflux/README.md).

---

## Citation

```bibtex
@misc{texflux2026,
  title  = {Stably Wrong: Temporal Filtering Stabilises Hallucination in Generative Video Super-Resolution},
  author = {Tang, Guofu and Lai, Jiaxing},
  year   = {2026},
  url    = {https://github.com/PLANCK234/TexFlux}
}
```

## License

Code, proofs and documentation: [MIT](LICENSE). Network definitions derived from EDSR and BasicSR keep their original licences
([`baselines/LICENSE-EDSR`](baselines/LICENSE-EDSR), [`vsr_reproduction/LICENSE-BasicSR`](vsr_reproduction/LICENSE-BasicSR)).
REDS, STAR, Real-ESRGAN, EDVR and DGAF-VSR are the work of their authors and are not redistributed here.
