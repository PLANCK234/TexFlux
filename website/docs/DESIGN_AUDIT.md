# Design audit

## System

- **Type:** Source Serif 4 (headlines, lede), Inter (body, UI), JetBrains Mono (numbers, code), KaTeX (math), all self-hosted. Prose
  measure 42rem; wide figures up to 76rem; sticky scroll-aware table of contents on desktop.
- **Colour:** the brief's palette for UI tokens (#FAFAF7 background, research blue, transport cyan, fidelity amber, error red,
  verified green), plus a fully designed dark theme (`#12151B`), not an inversion. Theme follows the OS and can be toggled; the choice persists.
- **Method identity:** one colour per transport family, everywhere: bilinear blue, BFECC teal, cubic amber, Lanczos plum, neutral grey
  (none/OGWM/nearest). Variants share the family hue with a dash pattern, so identity never relies on colour alone. The 4-hue set was
  validated with the dataviz skill's validator for **all pairs** (scatter-safe) in both themes: light worst CVD ΔE 10.3, normal 18.9;
  dark worst CVD ΔE 11.0, normal 16.4. The brief's purple for Lanczos failed against blue (ΔE 1.0 under deuteranopia) and was moved to plum.
- **Charts:** 2px lines, ≥8px markers with surface rings, hairline grid, one y-axis, legend for ≥2 series, crosshair tooltips,
  diverging blue–grey–red for the benefit map.

## Review loop (screenshots inspected, issues fixed)

| Issue found in screenshots | Fix |
|---|---|
| Hero headline wrapped badly; mirrored patch looked kaleidoscopic | explicit line break; show the original 64×64 quadrant |
| Sandbox defaults saturated (texture gone or ×20) | defaults moved to δ = 0.3, period 8 |
| y-axis labels collided with ticks | wider left margins |
| Fourier plots clipped amplifying kernels | data-driven y domains |
| AR(2) sliders visible in AR(1) mode (`hidden` overridden by CSS) | global `[hidden]` rule |
| Periodogram dots missing (segments overran the series) | segment count from data length |
| Null-space vector was a spike, not "hidden texture" | project a fixed high-frequency pattern onto the null space |
| Crowded log ticks; colliding end labels in convergence plot | tick thinning; legend carries the orders |
| Dependency graph labels overlapped (10 narrow columns) | 5×2 layout; scoped SVG CSS |
| Legend/tooltip swatches stretched to 100% width | `.chart > svg`, `.graph > svg` |
| Mobile: equations overflowed, diagram unreadable | split equations; tags flow below; diagram scrolls at legible size |
| Readout grid showed grey filler cells | bordered cells with gaps |

## Accessibility

Skip link; landmarks; keyboard-operable controls (native inputs/buttons, `aria-pressed` toggles, studio keys space/←/→, graph nodes
focusable); sortable headers are buttons with `aria-sort`; every chart has a title, axis labels, a legend and a table or readout
equivalent; reduced-motion users start paused; KaTeX outputs MathML; static figures and tables work without JavaScript (tested).
Known gaps: chart tooltips are pointer-only (values are available in adjacent tables); no formal WCAG audit tool was run.

## Deliberate deviations from the brief

- No Astro/React/Tailwind/D3/TanStack/Shiki: four pages with small, custom instruments did not justify a framework, and the result has
  no runtime dependencies and a 200 KB total JavaScript budget. The Lean highlighter is a 40-line tokenizer.
- No 3-D/WebGL, parallax or decorative motion; the only animation computes the mechanism it shows.
- Cards are used only for findings, limitations and readouts.
