# Skills, tools and agents actually used

Discovery: the session offered these skills: `dataviz`, `artifact-design`, `artifact-diagramming`, `artifact-capabilities`, `pdf`,
`docx`, `pptx`, `xlsx`, `deep-research`, `skill-creator`, `code-review`, `simplify`, `run`, plus browser/computer-use skills. No repository-local or
user-level frontend, D3, Remotion, Manim, Three.js, GSAP or Playwright *skills* were installed. MCP servers: Claude Docs only (not relevant).

| Used | For |
|---|---|
| **dataviz** skill | chart method (form, marks, legends, tooltips, anti-patterns) and its `validate_palette.js` to validate the method palette for colour-vision deficiency, all pairs, light and dark |
| General-purpose **subagent** (one) | independent scientific audit of every claim on the site against the paper, results and Lean (findings in SCIENTIFIC_AUDIT.md) |
| Playwright 1.65 (npm) with the locally cached Chromium | 21 end-to-end tests, section-by-section screenshots, performance measurements |
| Node 26 `node:test` | numerical regression tests |
| KaTeX 0.16 (npm) | build-time math rendering |
| @fontsource packages (OFL) | self-hosted Source Serif 4, Inter, JetBrains Mono |
| Python 3.11 (conda env `coursework`): NumPy, OpenCV | data extraction, media generation with the paper's own `texflux/eptp` code |
| Lean 4 / Lake (local elan) | `lake build`, `Audit.lean` axiom audit |

Not used (not installed or not needed): Astro, React, Tailwind, D3, Observable, Plotly, TanStack Table, Shiki, Remotion, Manim, Three.js,
GSAP/Motion, ffmpeg, Lighthouse, Vercel. No third-party package was installed beyond KaTeX, Playwright and the three font packages.
The design, performance, accessibility and reproducibility reviews were not run as separate agents.
