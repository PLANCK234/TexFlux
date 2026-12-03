# Implementation report

## What was built

A static, dependency-light research website in `website/` (GitHub Pages ready, base-path independent):

| Page | Content |
|---|---|
| `index.html`, Paper | Hero with a live transport demonstration on a real REDS texture patch; 30-second summary; problem, mechanism (Props 1, 2, 3, 5), benefit criterion (Prop 6, local-not-global), limits of control (Theorem 1); evidence (E6–E9, Table 1 and Table 2 generated from data, paper figures); frame-accurate comparison studio; DGAF-VSR and cost; limitations and negative results; motivating-pipeline story player; reproduction; BibTeX |
| `lab.html`, Interactive Lab | Transport sandbox (10 operators, 2-D, live theory vs measurement), Fourier lab (weights, q, φ, qᴺ, \|R\|, linked frequency), moment-defect lab (drift De/c vs grid size), convergence paradox (E7/E7b data), temporal statistics (AR(1)/AR(2), ACF, spectrum, Eqs. 16/19/21), E9 out-of-sample, benefit phase diagram (exact Lean closed form, E8 band presets), non-identifiability (stacked operator, singular values, ‖u‖²/4 bound) |
| `results.html`, Experiments | Equal-warp headline tables; explorer over 5,460 per-scene rows with filters, aggregate/per-scene views, 95% CIs, metric directions, trade-off chart, scene inspection, column visibility, CSV/JSON export |
| `proofs.html`, Lean Proofs | Counts and axioms (build-time, from sources and audit), verified/assumed/numerical/empirical scope, theorem-to-paper matrix, searchable explorer with highlighted statements and sources, GitHub links, dependency graph |

Architecture: hand-written HTML pages + vanilla ES modules (no framework, no bundler), lazily mounted per section; KaTeX rendered
at **build** time (pages read fine without JavaScript); self-hosted OFL fonts; no CDN, no tracking. Astro/React/D3/TanStack were not
used: the interactive parts are small, custom SVG/Canvas code, and the whole site has one runtime dependency (none at runtime;
KaTeX only at build time). See DESIGN_AUDIT.md for the trade-off.

## Data pipeline

`scripts/extract_data.py` (results → `public/data/*.json`, each with source paths and git blob hashes) ·
`scripts/extract_lean.mjs` (Lean sources + axiom audit → `lean.json`) · `scripts/make_media.py` (cached frames → WebP sequences,
no inference) · `scripts/validate_data.mjs` (schema) · `scripts/build.mjs` (pages, tables, KaTeX, assets, provenance manifest) ·
`scripts/verify_claims.mjs` (claim registry).

## Real vs simulated

- **From real experiments:** all tables, the explorer, convergence plots (E7/E7b), E9 panel, E8 band presets, studio clips (the paper's
  own propagation code re-run at a = 0.8 on cached generator output of validation-6 clips 120/192/096), Motivating-pipeline panels (cached videos),
  paper figures, hero texture patch (REDS ground truth).
- **Theoretical:** Fourier lab, moment defect, phase diagram (closed forms; regression-tested against the paper and Lean).
- **Simulations (labelled, fixed seeds, not evidence):** transport sandbox, stochastic texture explorer, null-space demo, hero animation.

## Checks

| | Status |
|---|---|
| `npm test`: 11 numerical regression tests | pass |
| `npm run validate` | pass |
| `verify_claims.mjs`: 31 claims | 31/31 |
| `npm run e2e`: 21 Playwright tests under `/TexFlux/`, including 5 viewports, no-JS, keyboard, export, sync | 21/21 pass |
| Lean `lake build` + `Audit.lean` (local) | pass, 82 theorems, standard axioms only |
| Independent scientific review | 7 errors found and fixed (SCIENTIFIC_AUDIT.md) |
| Visual review | screenshots of every section, desktop/mobile, light/dark; issues fixed (DESIGN_AUDIT.md) |

## Deviations from the brief

- No Astro/React/Tailwind/D3/Shiki/TanStack/Remotion/Manim: equivalent features were implemented directly (see DESIGN_AUDIT.md).
  There is no pre-rendered teaser video; the hero is a live, real computation instead.
- The paper's numbering is used: the local benefit criterion is **Proposition 6** (the brief said 7).
- The comparison "studio" uses WebP frame sequences instead of H.264 video: ffmpeg was not installed, and a shared frame clock gives
  exact synchronisation and frame stepping. Fullscreen, zoom 1–4× with linked pan, wipe, high-band and x–t views are implemented.
- Only one independent review agent (scientific auditor) was run; the design, performance, accessibility and reproducibility
  reviews were done by the main agent with automated tests and screenshots, and are reported as such.
- E8 bands are offered as parameter presets, not plotted on the map, because band summaries do not share the map's other parameters.

## Incomplete / not done

- Not deployed and nothing committed or pushed (needs the owner's decision; see below).
- `public/media` (31 MB of WebP frames) is generated from data outside the repository (`E:/data/val6`). For CI to build the
  studio it must be committed, or `make_media.py` must run where the frames exist.
- No user-facing PDF export of interactive figures; no Lighthouse run (measurements in PERFORMANCE_REPORT.md instead).

## Deployment status

Not deployed. To deploy: commit `website/` (including `public/media`, `data-src/lean_audit.txt`, `package-lock.json`) and
`.github/workflows/website.yml`; enable *Settings → Pages → Source: GitHub Actions*; push to `main`. The site will be at
`https://planck234.github.io/stably-wrong/`, which should then be checked in a browser.
