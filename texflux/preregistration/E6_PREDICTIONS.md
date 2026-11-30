# E6 pre-registration: direct test of the long-sequence steady state (real generator)

Written before the E6 run (2026-11-29). Only one smoke test had been run, on a different frame (REDS4 000, frame 50) and 12 frames,
checking only that the code ran; no values were inspected. This file, `e6_verdict.py`, `../experiments/longseq/steady_state.py`,
`../eptp/transports_ext.py` and `../eptp/eptp.py` were hashed (SHA-256) beforehand; the hash file is archived and not part of this
release.

## Setup

- **Source image:** REDS4 011 frame 0 (development set), region 168×320, mirrored into a periodic 336×640 image.
- **Translation:** exact Fourier shift at velocities v1 = (12/32, 7/32) and v2 = (20/32, 3/32) pixels per frame, 400 frames; steady-state
  window frames 100–399.
- **Generator:** each frame is downscaled ×1/4 with MATLAB bicubic (uint8) and passed through the official Real-ESRGAN x4plus, both with
  periodic padding. The generator output is the propagation input.
- **Schemes:** L, C (cubic), LZ (Lanczos-4), B, BC (BFECC + limiter), OGc (the OGWM of DGAF-VSR, coordinate-centred correct version),
  a ∈ {0.4, 0.6, 0.8}. First with exact flow and no occlusion; then with DIS flow and occlusion handling (L, B, OGc, a ∈ {0.6, 0.8}).
- **Measurement:** Fourier decomposition of luma in the frame co-moving with the scene, 10 radial bands (0–0.5 cycles/pixel, DC
  excluded).
  - Coherent gain G: measured vs. the closed form R = (1−a)/(1−aĤ).
  - Incoherent energy ratio: measured vs. the linear model and the i.i.d. formula.

## Predictions (decided mechanically by `e6_verdict.py`)

| ID | Statement | Holds if |
|---|---|---|
| P1 | Linear schemes (L, C, LZ, OGc) follow the steady-state closed form exactly under exact flow (OGc with its closed-form $\lambda(r)$) | every band, every a, both velocities: $\lvert G_{\rm meas}-G_{\rm closed}\rvert\le0.01$, and the incoherent ratio within 2% of the linear model |
| P2 | Limited BFECC (B, BC) approximately follows the BFECC closed form (the limiter is nonlinear) | every band, every a, both velocities: $\lvert G_{\rm meas}-G_{\rm closed}\rvert\le0.05$ |
| P2b | BFECC has a higher coherent gain than bilinear | every band with lower edge ≥ 0.1, every a, both velocities: ${\rm Re}\,G_B>{\rm Re}\,G_L$ |
| P3 | Real generator hallucinations are positively correlated in time, so averaging is weaker than the i.i.d. formula predicts | bands with lower edge ≥ 0.25: $\rho_1>0$ (both velocities), and the measured incoherent ratio of L and B at a = 0.8 exceeds the i.i.d. prediction |
| P4 | Estimated (DIS) flow adds dissipation, but the BFECC advantage remains | bands with lower edge ≥ 0.25, a ∈ {0.6, 0.8}, both velocities: ${\rm Re}\,G^{\rm DIS}<{\rm Re}\,G^{\rm exact}$ (L and B), and ${\rm Re}\,G^{\rm DIS}_B>{\rm Re}\,G^{\rm DIS}_L$ |

Reported only: coherent gain of OGc vs. B; the transient; OGc under DIS.

**Outcome:** P1, P2b, P3 held (P1 max deviation 4e-4). P2 failed (max deviation 0.093 for cubic BFECC, because the limiter clips
cubic overshoot; bilinear BFECC: 0.020; re-check in `e6_limiter_fix.py`). P4 failed in its first half — DIS flow did not lower the coherent gain (by up to
+0.02) — while the BFECC advantage under DIS held (≥ 0.038). The i.i.d. formula underestimated the incoherent energy by 1.5–2×,
which motivated E6b.
