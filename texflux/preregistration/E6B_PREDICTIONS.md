# E6b pre-registration: does the correlated-texture model explain the E6 residual?

Written before the run (2026-11-30).

- This file, `e6b_verdict.py` and `../experiments/longseq/ar1_check.py` were hashed (SHA-256) beforehand; the hash file is archived and
  not part of this release.
- Sequences and generator are identical to E6. The only E6 fact already seen is that the i.i.d. prediction underestimates by 1.5–2× (P3).

## Predictions

Cells: bands with lower edge ≥ 0.1 cycles/pixel (8 bands) × schemes {L, B, OGc} × a ∈ {0.4, 0.6, 0.8} × two velocities, 144 cells.

| ID | Statement | Holds if |
|---|---|---|
| Q1 | The AR(1) prediction is closer to the measurement than the i.i.d. one | in at least 90% of cells, the relative error of AR(1) < that of i.i.d. |
| Q2 | Absolute accuracy of AR(1) | median relative error over all cells ≤ 0.15 |
| Q3 | The closed-form model (coherent part $\lvert R\rvert^2$ plus linear incoherent part) explains the output energy | ≥ 0.99 of the energy in every cell for L and OGc (the linear schemes) |

B has a limiter and is nonlinear; its values enter Q1 and Q2 only, not Q3.

**Outcome:** all three held — Q1 144/144 cells; Q2 median relative error 0.035 (i.i.d.: 0.40); Q3 minimum energy explained 0.9997.
