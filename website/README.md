# Stably Wrong — project website

Static research website for *Stably Wrong: Temporal Filtering Stabilises Hallucination in Generative Video
Super-Resolution*: paper overview, interactive lab, experiment explorer and Lean 4 proof explorer. No framework, no runtime
dependencies, no external requests; works under any base path (GitHub Pages project sites included).

```
website/
  src/pages/        index, lab, results, proofs (HTML + LaTeX in \( \) / \[ \], rendered by KaTeX at build time)
  src/js/           numerics.js (kernels, transports, closed forms), plot.js (SVG charts), one module per instrument
  src/css/          design system (light + dark)
  scripts/          extract_data.py, extract_lean.mjs, make_media.py, build.mjs, tables.mjs, validate_data.mjs, verify_claims.mjs, serve.mjs
  public/           data/ (extracted JSON with provenance), media/ (WebP frames, generated)
  data-src/         lean_audit.txt (output of `lake env lean Audit.lean`)
  tests/            numerics.test.mjs (vs paper references), e2e/ (Playwright)
  docs/             inventory, claim registry, audits, reports
```

## Commands

```bash
npm ci
npm run data       # results + Lean sources -> public/data   (python on PATH)
npm run media      # only where the validation-6 frames exist (E:/data/val6); no model inference
npm run validate   # data schema
npm test           # numerical regression tests
npm run build      # -> dist/, then verify the claim registry
npm run e2e        # Playwright, served under /stably-wrong/
npm run serve      # http://localhost:4173/
```

Refresh the Lean audit after changing `formal/`: `cd ../formal && lake env lean Audit.lean > ../website/data-src/lean_audit.txt`.

## Deployment

`.github/workflows/website.yml` builds, tests and deploys to GitHub Pages on pushes to `main` (enable *Pages → Source: GitHub
Actions* first). `public/media` must be committed for the studio to work in CI builds.

## Scientific rules this site follows

Numbers come from `texflux/results/**` and the paper; prose numbers are listed in `docs/claim_registry.json` and checked on every
build. Simulations are labelled as such. Limitations and failed predictions are shown with the results. The paper's numbering is
authoritative (the local benefit criterion is Proposition 6).
