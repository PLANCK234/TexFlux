# Scientific audit

Two layers of checking: automated checks that run on every build, and one independent review by a separate agent.

## Automated (run in CI)

| Check | Tool | Result (2026-11-30) |
|---|---|---|
| Browser engine vs the paper's float64 reference kernels: max first-moment defects, max gains, 1-D convergence errors (E7b) | `tests/numerics.test.mjs` | match to ≤1e-8 relative |
| Closed-form N-step amplitudes vs the values stored with the cv2.remap measurements (E1, 324 rows) | same | match to 1e-7; vs measurement < 1e-4 |
| Keys defect Eq. (5), BFECC map (Prop. 3), steady state (Prop. 2), AR(1) law and 2.85× (Prop. 5), E_temp (Eq. 21) | same | pass |
| `benefitF` equals the Lean model; slope −2Λ; counterexample E(2/3) = 0 | same | pass |
| Null-space vector is invisible to the degradation (Theorem 1 demo) | same | pass |
| OGWM weights (Prop. 4) | same | pass |
| 31 prose numbers: present in the paper, present on the page, and (where a result file exists) equal after rounding | `scripts/verify_claims.mjs` + `docs/claim_registry.json` | 31/31 |
| Data schema, finite values, duplicates, metric directions, provenance hashes, stale Lean audit | `scripts/validate_data.mjs` | pass |
| Lean: 82 theorems, 0 `sorry`, axioms only `propext`, `Classical.choice`, `Quot.sound`; `lake build` succeeds | `extract_lean.mjs`, `lake build`, `Audit.lean` | pass (run locally) |

## Independent review (Agent A, Scientific Auditor)

A separate agent read every page and module against `main.tex` (working copy), the result files and the Lean sources, without
editing anything. It reported 7 confirmed errors, all fixed:

1. Explorer row count "6,900" → **5,460** (4,020 val6 + 1,440 indep).
2. OGWM: λ_c is the *correct-coordinate, block-centre* version; the released code is λ_t = min(1, 4r) and samples at xW/(W−1)−0.5. The wording now says so.
3. Phase lab claimed band optima within 0.05 of E8; true only when searching a ≤ 0.95 like E8 (gap 0.09 over a ≤ 0.99). The search range in band mode was changed and the text now states both.
4. E9 transfer "14–24%" pooled two quantities; now "14–15% (kept energy), 22–24% (temporal error)".
5. Bias invisibility is Eq. (20), not (19).
6. The site called the paper anonymous, but the current PDF names the authors. The site now uses the paper's author block.
7. A broken LaTeX line break in the Prop. 6 closed form on the lab page.

Minor suggestions adopted: softened the summary headline (Theorem 1 is a worst-case bound in the joint null space); Prop. 6
assumptions (ν zero-mean, b⊥ ⊥ g) stated on the paper page; E9 tagged post hoc on the paper page; cost table notes that DIS was
timed on a local CPU; the provenance sentence no longer claims all prose numbers are machine-read; unlimited Lanczos-4 listed among
the independent-evaluation transports; pipeline-diagram subscript fixed.

## Findings about the paper itself (resolved 2026-11-30)

These were reported to the authors and have since been fixed in `texflux/paper/main.tex`, the PDF and the arXiv package; the site
follows the corrected text.

- **Prop. 6 modelling assumption (fixed).** The statement now says that h acts on the coherent texture and that the AR(1) random
  texture keeps the exact-transport law (Eq. 17), which is where (1−ρ)σ² in Λ comes from, and notes that the term would read
  (1−hρ)σ² if h also attenuated the random texture. This matches `benefitF` in `formal/TexFlux/Benefit.lean`.
- **E8 best fixed weight (fixed).** `E8_benefit.json` gives 25.1247 dB (v1, a = 0.8); paper and site now say 25.12 dB.
- **Cost table (fixed).** The paper now says the 113 ms DIS flow (both directions plus the occlusion check) was timed separately on a
  16-thread desktop CPU, not on the RTX A6000.
- **Layout (fixed).** The PDF is built with the ICCV `[review]` layout (line numbers, review header) with the author block shown, so
  it does not read as an accepted camera-ready paper. The site still states "not peer-reviewed, not accepted".
- **Old numbering in Lean comments (fixed).** Docstrings in `formal/TexFlux/*.lean` now use the current paper's numbering (e.g.
  `Benefit.lean` is Prop. 6, `Steady.lean` Prop. 2); results that the current paper no longer numbers (stability, fusion energy) say
  so. Comments only; no theorem statement or proof changed.

## What is theory, simulation, empirical

Every lab instrument carries a tag. Closed forms (Fourier lab, moment defect, phase diagram) are **theory**. The transport sandbox,
the stochastic-texture explorer and the null-space demo are **simulations** with fixed seeds, explicitly not evidence. Convergence,
E9, the explorer, the tables and the studio are **empirical**, read from the result files; post hoc analyses are tagged as such.
