/-
TexFlux — fusion energy (not numbered in the current paper), incoherent averaging (i.i.d. case of Prop. 5) and its generalisation to temporally correlated
(AR(1)) generated texture (Prop. 5), and the conditions under which the coherent/incoherent decomposition
of the output energy is exact.

Stochastic statements are proved at the level that the derivation uses: geometric series (i.i.d. case) and the linear
stationary second-moment equations (correlated case); the equations themselves are the standard covariance recursions of
s_t = x s_{t-1} + (1-a) n_t with n_t = ρ n_{t-1} + ε_t (ε white, independent of the past).
-/
import Mathlib

open Complex

namespace TexFlux

/-- **Fusion energy** (earlier draft: Lemma 2). -/
theorem fusion_energy {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (α : ℝ) (u v : E) :
    ‖α • u + (1 - α) • v‖ ^ 2 = α * ‖u‖ ^ 2 + (1 - α) * ‖v‖ ^ 2 - α * (1 - α) * ‖u - v‖ ^ 2 := by
  rw [norm_add_sq_real, norm_sub_sq_real, norm_smul, norm_smul, real_inner_smul_left, real_inner_smul_right,
    Real.norm_eq_abs, Real.norm_eq_abs, mul_pow, mul_pow, sq_abs, sq_abs]
  ring

/-- **Prop. 5, i.i.d. case (exact transport):** Σ_k ((1-a) a^k)² = (1-a)/(1+a). -/
theorem iid_variance {a : ℝ} (h0 : 0 ≤ a) (h1 : a < 1) :
    ∑' k : ℕ, ((1 - a) * a ^ k) ^ 2 = (1 - a) / (1 + a) := by
  have h : ∀ k : ℕ, ((1 - a) * a ^ k) ^ 2 = (1 - a) ^ 2 * (a ^ 2) ^ k := fun k => by ring
  simp_rw [h]
  rw [tsum_mul_left, tsum_geometric_of_lt_one (by positivity) (by nlinarith)]
  have : (1 - a ^ 2) = (1 - a) * (1 + a) := by ring
  rw [this]
  have h2 : (1 - a) ≠ 0 := by linarith
  field_simp

/-- Flicker of the i.i.d. part: the motion-compensated difference (1-a)(n_t - ν_{t-1}) has variance
(1-a)²(1 + (1-a)/(1+a)) Σ = 2(1-a)²/(1+a) Σ; relative to the input's 2Σ the ratio is (1-a)²/(1+a). -/
theorem iid_flicker {a : ℝ} (h : 1 + a ≠ 0) : (1 - a) ^ 2 * (1 + (1 - a) / (1 + a)) = 2 * (1 - a) ^ 2 / (1 + a) := by
  field_simp; ring

/-- Corollary: restoring the incoherent energy with g² = (1+a)/(1-a) raises the flicker ratio to 1 - a. -/
theorem restore_energy_flicker {a : ℝ} (h1 : 1 - a ≠ 0) (h2 : 1 + a ≠ 0) :
    (1 - a) ^ 2 / (1 + a) * ((1 + a) / (1 - a)) = 1 - a := by
  field_simp

/-- **Prop. 5 (AR(1) texture, exact transport).** If the stationary moments satisfy
  D = aρD + (1-a)N   (D = Cov(ν_t, n_t)),   V = a²V + 2a(1-a)ρD + (1-a)²N   (V = Var ν_t),
then V/N = (1-a)(1+aρ) / ((1+a)(1-aρ)) — the i.i.d. value (ρ = 0) times (1+aρ)/(1-aρ). -/
theorem ar1_variance {a ρ N D V : ℝ} (ha0 : 0 ≤ a) (ha1 : a < 1) (hρ : |ρ| < 1)
    (hD : D = a * ρ * D + (1 - a) * N) (hV : V = a ^ 2 * V + 2 * a * (1 - a) * ρ * D + (1 - a) ^ 2 * N) :
    V = (1 - a) * (1 + a * ρ) / ((1 + a) * (1 - a * ρ)) * N := by
  have h1 : 1 - a * ρ ≠ 0 := by
    have := abs_lt.mp hρ; nlinarith [abs_nonneg ρ]
  have h2 : (1 + a) * (1 - a * ρ) ≠ 0 := mul_ne_zero (by linarith) h1
  have hk : (1 - a) * (V * (1 + a) - (2 * a * ρ * D + (1 - a) * N)) = 0 := by linear_combination hV
  have k1 : V * (1 + a) = 2 * a * ρ * D + (1 - a) * N := by
    rcases mul_eq_zero.mp hk with h | h
    · exact absurd h (by linarith)
    · linarith
  rw [div_mul_eq_mul_div, eq_div_iff h2]
  linear_combination (1 - a * ρ) * k1 + 2 * a * ρ * hD

/-- Flicker with AR(1) texture: Var(n_t - ν_{t-1}) = N + V - 2ρD = 2(1-ρ)N / ((1+a)(1-aρ)); relative to the input's
2(1-ρ)N the flicker ratio is (1-a)²/((1+a)(1-aρ)), i.e. the i.i.d. ratio divided by (1-aρ). -/
theorem ar1_flicker {a ρ N : ℝ} (h1 : 1 - a * ρ ≠ 0) (h2 : 1 + a ≠ 0) :
    N + (1 - a) * (1 + a * ρ) / ((1 + a) * (1 - a * ρ)) * N - 2 * ρ * ((1 - a) * N / (1 - a * ρ))
      = 2 * (1 - ρ) * N / ((1 + a) * (1 - a * ρ)) := by
  field_simp; ring

/-- The general (complex) version used for real transports: with x = aĤ and AR(1) coefficient ρ (complex allowed),
z = x·conj ρ, the stationary equations give V(1 - |x|²) = (1-a)² N (1 - |z|²)/|1 - z|². The key identity: -/
theorem re_one_add_div {z : ℂ} (hz : z ≠ 1) :
    1 + 2 * (z / (1 - z)).re = (1 - Complex.normSq z) / Complex.normSq (1 - z) := by
  have hz' : 1 - z ≠ 0 := sub_ne_zero.mpr (Ne.symm hz)
  have hn : Complex.normSq (1 - z) ≠ 0 := by rwa [Ne, Complex.normSq_eq_zero]
  rw [Complex.div_re, eq_div_iff hn]
  have e1 : z.re * (1 - z).re / Complex.normSq (1 - z) * Complex.normSq (1 - z) = z.re * (1 - z).re := div_mul_cancel₀ _ hn
  have e2 : z.im * (1 - z).im / Complex.normSq (1 - z) * Complex.normSq (1 - z) = z.im * (1 - z).im := div_mul_cancel₀ _ hn
  have e3 : (1 + 2 * (z.re * (1 - z).re / Complex.normSq (1 - z) + z.im * (1 - z).im / Complex.normSq (1 - z))) * Complex.normSq (1 - z)
      = Complex.normSq (1 - z) + 2 * (z.re * (1 - z).re / Complex.normSq (1 - z) * Complex.normSq (1 - z))
        + 2 * (z.im * (1 - z).im / Complex.normSq (1 - z) * Complex.normSq (1 - z)) := by ring
  rw [e3, e1, e2]
  simp only [Complex.normSq_apply, Complex.sub_re, Complex.sub_im, Complex.one_re, Complex.one_im]
  ring

/-- Prop. 5, general form: if D(1 - z) = (1-a)N (N real) and V(1 - |x|²) = (1-a)²N + 2(1-a) Re(z D), then
V(1 - |x|²) = (1-a)² N (1 - |z|²)/|1 - z|². -/
theorem correlated_variance {a N V : ℝ} {x z D : ℂ} (hz : z ≠ 1)
    (hD : D * (1 - z) = (1 - a) * N) (hV : V * (1 - Complex.normSq x) = (1 - a) ^ 2 * N + 2 * (1 - a) * (z * D).re) :
    V * (1 - Complex.normSq x) = (1 - a) ^ 2 * N * ((1 - Complex.normSq z) / Complex.normSq (1 - z)) := by
  have hz' : 1 - z ≠ 0 := sub_ne_zero.mpr (Ne.symm hz)
  have hD' : D = ((1 - a) * N : ℝ) / (1 - z) := by rw [eq_div_iff hz']; push_cast; exact hD
  rw [hV, ← re_one_add_div hz, hD']
  have : (z * (((1 - a) * N : ℝ) / (1 - z))).re = (1 - a) * N * (z / (1 - z)).re := by
    rw [mul_div_assoc', mul_comm z, mul_div_assoc, Complex.re_ofReal_mul]
  rw [this]; ring

/-- Sanity check: with Ĥ = 1 and real ρ the general form reduces to `ar1_variance`. -/
example {a ρ : ℝ} (h1 : 1 - a * ρ ≠ 0) (h2 : 1 - a ^ 2 ≠ 0) (h3 : 1 + a ≠ 0) :
    (1 - a) ^ 2 * ((1 - (a * ρ) ^ 2) / (1 - a * ρ) ^ 2) / (1 - a ^ 2) = (1 - a) * (1 + a * ρ) / ((1 + a) * (1 - a * ρ)) := by
  have : (1 - a ^ 2) = (1 - a) * (1 + a) := by ring
  rw [this] at h2 ⊢
  have h4 : 1 - a ≠ 0 := by intro h; apply h2; rw [h]; ring
  field_simp; ring

/-- **Decomposition (review item 2.7).** On a finite probability space, if the incoherent output M has zero mean then the
expected output energy splits exactly: E|RC + M|² = |RC|² + E|M|² (the cross term vanishes). Without E M = 0 it need not. -/
theorem energy_split {Ω : Type*} [Fintype Ω] (p : Ω → ℝ) (hp : ∑ ω, p ω = 1) (c : ℂ) (M : Ω → ℂ)
    (h0 : ∑ ω, (p ω : ℂ) * M ω = 0) :
    ∑ ω, p ω * Complex.normSq (c + M ω) = Complex.normSq c + ∑ ω, p ω * Complex.normSq (M ω) := by
  have e : ∀ ω, p ω * Complex.normSq (c + M ω) =
      p ω * Complex.normSq c + p ω * Complex.normSq (M ω) + 2 * (p ω * (c * (starRingEnd ℂ) (M ω)).re) := by
    intro ω; rw [Complex.normSq_add]; ring
  simp_rw [e]
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.sum_mul, hp, one_mul, ← Finset.mul_sum]
  have : ∑ ω, p ω * (c * (starRingEnd ℂ) (M ω)).re = (c * (starRingEnd ℂ) (∑ ω, (p ω : ℂ) * M ω)).re := by
    rw [map_sum, Finset.mul_sum, Complex.re_sum]
    refine Finset.sum_congr rfl fun ω _ => ?_
    rw [map_mul, Complex.conj_ofReal, mul_left_comm, Complex.re_ofReal_mul]
  rw [this, h0]; simp

end TexFlux
