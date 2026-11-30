# Research asset inventory

Repository state inspected: HEAD `4408152` (Revision 3). The working copy of `texflux/paper/main.tex` and `main.pdf` was newer than HEAD
(uncommitted; on 2026-11-30 it was switched to the `[review]` layout with the author block shown, and four audit findings were fixed). The site follows the working copy. Lean sources in
`formal/` are unchanged from HEAD.

Licensing: the repository has no LICENSE file. None was added; the owner decides. REDS frames (Nah et al., CVPR-W 2019) are
distributed by the dataset authors under CC BY 4.0, and the site credits them in the footer.

| Asset | Type | Scientific meaning | Experiment | Paper ref. | Public on site? | Processing |
|---|---|---|---|---|---|---|
| `texflux/paper/main.tex`, `numbers.tex`, `indep_table.tex` | LaTeX | Source of truth for statements, numbers, numbering | all | — | Text quoted; numbers checked by `verify_claims.mjs` | none |
| `texflux/paper/main.pdf` | PDF | Compiled paper (`[review]` layout, with author names) | all | — | Yes, `paper/texflux.pdf` | copied unchanged |
| `texflux/figures/fig_budget.*` | figure | Energy budget per band, coherent/incoherent | E6 | Fig. 2 | Yes | copied |
| `texflux/figures/fig_theory_checks.*` | figure | Closed form vs measured; AR(1) law; convergence | E6, E6b, E7 | Fig. 1 | Yes | copied |
| `texflux/figures/fig_phase.*` | figure | Local criterion map; PSNR vs weight, oracle | E8 | Fig. 3 | Yes | copied |
| `texflux/figures/fig_frontier.*` | figure | LPIPS/PSNR/E_temp vs RAFT warp | indep | Fig. 4 | Yes | copied |
| `texflux/figures/fig_qualitative_*.*` | figure | Crops, high band, x–t slices | val6 | Fig. 5, 6 | Yes | copied |
| `texflux/figures/fig_e1_response.*`, `fig_e6_steady.*` | figure | Older supplementary figures | E1, E6 | — | Copied to `figures/` (not referenced in pages) | copied |
| `texflux/figures/fig_frontier_dev.*`, `fig_frontier_val5.*`, `fig_e2/e3*` | figure | Development / val5 frontiers, E2/E3 | dev, val5 | — | No (superseded by the paper's figures) | — |
| `texflux/results/synthetic/E1.json` | JSON | cv2.remap amplitude/phase vs closed form | E1 | §4 | Data → `data/e1.json`; used in tests | extracted |
| `texflux/results/theory/convergence_order.json` | JSON | 2-D error vs N at fixed CFL | E7 | Fig. 1c, §5.1 | Yes (lab plot) | extracted |
| `texflux/results/theory/moments.json` | JSON | Moment defects, gains, 1-D float64 convergence | E7b | Prop. 1, §5.1 | Yes (lab plot, table, tests) | extracted |
| `texflux/results/longseq/E6.json`, `E6_verdict.json` | JSON | Steady-state gain, incoherent energy, verdict | E6 (prereg.) | §5.1 | Data extracted; numbers quoted | extracted |
| `texflux/results/longseq/E6b_ar1*.json` | JSON | AR(1) law, 144 cells | E6b (prereg.) | §5.1 | Numbers quoted | — |
| `texflux/results/longseq/E8_benefit.json` | JSON | Error vs weight, oracle and plug-in, per-band β, ρ, h | E8 (post hoc) | Fig. 3, §5.1 | Yes (phase lab band presets) | extracted |
| `texflux/results/longseq/E9_oos.json` | JSON | Out-of-sample prediction, 1,728 cells | E9 (post hoc) | §5.1 | Yes (E9 panel) | extracted |
| `texflux/results/stats/hypothesis_stats.json` | JSON | Sign tests, Holm p, CI, d_z for val5/val6 | val5, val6 | Table 1 | Yes (table) | extracted |
| `texflux/results/val6/*.json` | JSON | Per-scene metrics, 7 generator/level cells × 13 configs × 60 scenes | val6 (prereg.) | Table 1 | Yes (explorer) | flattened |
| `texflux/results/indep/*.json` | JSON | RAFT/DIS warp, DISTS, E_temp, oracle over transports | indep (post hoc) | Table 2, Fig. 4 | Yes (table, explorer) | flattened |
| `texflux/results/compare/*`, `cost/*`, `controls/*`, `dev/*`, `val5/*`, `texture/*`, `stability/*` | JSON | DGAF comparison, cost, sharpen control, dev sweeps, val5 | various | §5.4, §5.5 | Numbers quoted (DGAF, cost); rest not shown | — |
| `texflux/preregistration/*` | MD, py, sha256 | Plans, verdict scripts, hashes | val5, val6, E6, E6b | App. B | Linked from the Reproduce section via the repository | — |
| `formal/TexFlux/*.lean` (8 files) | Lean 4 | 82 theorems + 15 definitions | — | Lemma 1, Props 1–6, Thm 1 | Yes (proof explorer) | parsed by `extract_lean.mjs` |
| `formal/Audit.lean` | Lean 4 | `#print axioms` for all 82 theorems | — | App. A | Output committed as `website/data-src/lean_audit.txt` | ran `lake env lean Audit.lean` |
| `texflux/videos/compare_*.mp4` (6 files, ~32 MB) | video | Direction-B 4-panel comparisons (input / STAR+LoRA / pipeline / GT), REDS val, hard | val5-era | §3 | Two clips as WebP panel sequences (6 MB) | cropped below burnt-in Chinese labels (they included a "SOTA" tag); not in git |
| `E:/data/val6/{gt,rdgcvt_hard}` | PNG frames | Validation-6 ground truth and cached generator output | val6 | Fig. 5, 6 | Three clips (120, 192, 096), re-propagated with the paper's code at a = 0.8, as WebP (25 MB) | `scripts/make_media.py`; no inference |
| `E:/data/val6/gt/120/00000040.png` | PNG | Ground-truth texture patch | — | — | 64×64 crop, mirror-extended (`media/patch_120.png`) | `make_media.py --patch-only` |
| Fine-tuned checkpoints (`ft_*.pt`) | weights | Generators/restorer | — | — | **No** (not distributed) | — |
| `research/`, `report.md`, course PDFs, `wild_videos/` | misc | Course material, older copies, wild footage | — | — | **No** (wild footage excluded for privacy; course files out of scope) | — |
