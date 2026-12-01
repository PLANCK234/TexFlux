/-
TexFlux — limits of control and the remaining propositions of the revision.

* `minimax_lower_bound`, `controller_lower_bound`, `nullspace_indistinguishable`: if two scenes produce the same observations
  (e.g. they differ by u in the joint null space of every frame's degradation operator, and the generator is a function of
  the low-resolution frames), then any controller that sees only the observations has worst-case squared error ≥ ‖u‖²/4.
* `local_is_not_global`: Prop. 6 is a local criterion — a concrete scene where small weights help but large weights hurt.
* `moment_correction`: the minimal correction w + α + βk restores both moment conditions.
* `zero_order_drift`: a per-step position defect e accumulates to (T/c)·e, independent of the grid size h.
* `temporal_error_static_part`, `temporal_difference_energy`, `geometric_cross_sum`: the ground-truth-relative temporal error
  only sees the random part; its energy expands as 2V − 2Re E[ν_t conj ν_{t-1}]; the cross sums of the autocovariance model.
-/
import Mathlib

open Complex

namespace TexFlux

/-- Any single estimate y is at squared distance ≥ ‖u‖²/4 from g or from g + u. -/
theorem minimax_lower_bound {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (y g u : E) :
    ‖u‖ ^ 2 / 4 ≤ max (‖y - g‖ ^ 2) (‖y - (g + u)‖ ^ 2) := by
  have tri : ‖u‖ ≤ ‖y - g‖ + ‖y - (g + u)‖ := by
    calc ‖u‖ = ‖(y - g) - (y - (g + u))‖ := by congr 1; abel
      _ ≤ ‖y - g‖ + ‖y - (g + u)‖ := norm_sub_le _ _
  set p := ‖y - g‖; set q := ‖y - (g + u)‖
  have hp : 0 ≤ p := norm_nonneg _; have hq : 0 ≤ q := norm_nonneg _
  rcases le_total p q with h | h
  · rw [max_eq_right (by nlinarith)]; nlinarith [norm_nonneg u]
  · rw [max_eq_left (by nlinarith)]; nlinarith [norm_nonneg u]

/-- Any controller that depends on the scene only through an observation that cannot tell g from g + u. -/
theorem controller_lower_bound {E O : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (obs : E → O) (ctrl : O → E) (g u : E) (h : obs (g + u) = obs g) :
    ‖u‖ ^ 2 / 4 ≤ max (‖ctrl (obs g) - g‖ ^ 2) (‖ctrl (obs (g + u)) - (g + u)‖ ^ 2) := by
  rw [h]; exact minimax_lower_bound _ g u

/-- Observation model of VSR: frames L_t = D_t g with linear degradations D_t, generator output Gen(L), plus anything else that
is a function of (L, Gen L). A perturbation u in the joint null space of all D_t is invisible to every such observation. -/
theorem nullspace_indistinguishable {E F X : Type*} [AddCommGroup E] [Module ℝ E] [AddCommGroup F] [Module ℝ F]
    {T : Type*} (D : T → E →ₗ[ℝ] F) (Gen : (T → F) → X) (g u : E) (hu : ∀ t, D t u = 0) :
    (fun t => D t (g + u), Gen (fun t => D t (g + u))) = (fun t => D t g, Gen (fun t => D t g)) := by
  have : (fun t => D t (g + u)) = fun t => D t g := by funext t; rw [map_add, hu t, add_zero]
  rw [this]

/-- Prop. 6 is local: g = 1, b = 1, h = 1/2, no random texture. The local criterion holds, the error vanishes at a = 2/3,
and at a = 0.95 it is larger again (exceeds the a = 2/3 optimum; the error is (2R(a) - 1)², R(a) = (1-a)/(1-a/2)). -/
theorem local_is_not_global :
    let R : ℝ → ℝ := fun a => (1 - a) / (1 - a / 2)
    let Err : ℝ → ℝ := fun a => (2 * R a - 1) ^ 2
    (1 - (1 / 2 : ℝ)) * ((1 : ℝ) * (1 + 1)) > 0 ∧ Err 0 = 1 ∧ Err (2 / 3) = 0 ∧ Err (19 / 20) > Err (2 / 3) ∧ Err (19 / 20) > 0 := by
  norm_num

lemma two_by_two (S0 S1 S2 r0 r1 : ℝ) (h : S0 * S2 - S1 ^ 2 ≠ 0) :
    (r0 * S2 - r1 * S1) / (S0 * S2 - S1 ^ 2) * S0 + (r1 * S0 - r0 * S1) / (S0 * S2 - S1 ^ 2) * S1 = r0 ∧
    (r0 * S2 - r1 * S1) / (S0 * S2 - S1 ^ 2) * S1 + (r1 * S0 - r0 * S1) / (S0 * S2 - S1 ^ 2) * S2 = r1 := by
  constructor
  · rw [div_mul_eq_mul_div, div_mul_eq_mul_div, ← add_div, div_eq_iff h]; ring
  · rw [div_mul_eq_mul_div, div_mul_eq_mul_div, ← add_div, div_eq_iff h]; ring

/-- Minimal moment correction of interpolation weights (taps k_i, i ∈ S): with S0 = |S|, S1 = Σk, S2 = Σk², Δ = S0 S2 - S1² ≠ 0,
w' = w + α + βk satisfies Σw' = 1 and Σ k w' = d. -/
theorem moment_correction {ι : Type*} (S : Finset ι) (k w : ι → ℝ) (d : ℝ)
    (hΔ : (S.card : ℝ) * (∑ i ∈ S, k i ^ 2) - (∑ i ∈ S, k i) ^ 2 ≠ 0) :
    let S0 : ℝ := S.card; let S1 := ∑ i ∈ S, k i; let S2 := ∑ i ∈ S, k i ^ 2
    let r0 := 1 - ∑ i ∈ S, w i; let r1 := d - ∑ i ∈ S, k i * w i
    let α := (r0 * S2 - r1 * S1) / (S0 * S2 - S1 ^ 2); let β := (r1 * S0 - r0 * S1) / (S0 * S2 - S1 ^ 2)
    (∑ i ∈ S, (w i + α + β * k i) = 1) ∧ (∑ i ∈ S, k i * (w i + α + β * k i) = d) := by
  intro S0 S1 S2 r0 r1 α β
  have e0 : ∑ i ∈ S, (w i + α + β * k i) = ∑ i ∈ S, w i + α * S0 + β * S1 := by
    simp only [Finset.sum_add_distrib, Finset.sum_const, nsmul_eq_mul, ← Finset.mul_sum, S0, S1]; ring
  have e1 : ∑ i ∈ S, k i * (w i + α + β * k i) = ∑ i ∈ S, k i * w i + α * S1 + β * S2 := by
    have : ∀ i ∈ S, k i * (w i + α + β * k i) = k i * w i + α * k i + β * k i ^ 2 := fun i _ => by ring
    rw [Finset.sum_congr rfl this, Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
  have hΔ' : S0 * S2 - S1 ^ 2 ≠ 0 := hΔ
  have key0 : α * S0 + β * S1 = r0 := (two_by_two S0 S1 S2 r0 r1 hΔ').1
  have key1 : α * S1 + β * S2 = r1 := (two_by_two S0 S1 S2 r0 r1 hΔ').2
  refine ⟨?_, ?_⟩
  · rw [e0, add_assoc, key0]; simp only [r0]; ring
  · rw [e1, add_assoc, key1]; simp only [r1]; ring

/-- Zero order of accuracy: K = Dist/(c h) steps, each displacing the content by e grid cells too much, give a physical drift
K·e·h = Dist·e/c, independent of h. -/
theorem zero_order_drift {Dist c h e : ℝ} (hc : c ≠ 0) (hh : h ≠ 0) : (Dist / (c * h)) * e * h = Dist * e / c := by
  field_simp

/-- In scene-aligned coordinates the ground truth is static, so the temporal difference of the error sees only the random part. -/
theorem temporal_error_static_part (s ν₁ ν₀ : ℂ) : (s + ν₁) - (s + ν₀) = ν₁ - ν₀ := by ring

/-- Energy of the temporal difference on a finite probability space: E|ν₁ - ν₀|² = E|ν₁|² + E|ν₀|² - 2 Re E[ν₁ conj ν₀]. -/
theorem temporal_difference_energy {Ω : Type*} [Fintype Ω] (p : Ω → ℝ) (ν₁ ν₀ : Ω → ℂ) :
    ∑ ω, p ω * Complex.normSq (ν₁ ω - ν₀ ω)
      = ∑ ω, p ω * Complex.normSq (ν₁ ω) + ∑ ω, p ω * Complex.normSq (ν₀ ω)
        - 2 * (∑ ω, p ω * (ν₁ ω * (starRingEnd ℂ) (ν₀ ω)).re) := by
  rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun ω _ => ?_
  rw [Complex.normSq_sub]; ring

/-- Cross sums of the autocovariance model: Σ_j x^j conj(x)^(j+d) = conj(x)^d / (1 - |x|²) for |x| < 1. -/
theorem geometric_cross_sum (x : ℂ) (hx : ‖x‖ < 1) (d : ℕ) :
    HasSum (fun j : ℕ => x ^ j * (starRingEnd ℂ) x ^ (j + d)) ((starRingEnd ℂ) x ^ d / (1 - (Complex.normSq x : ℂ))) := by
  have hn : ‖(Complex.normSq x : ℂ)‖ < 1 := by
    rw [Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg (Complex.normSq_nonneg x), Complex.normSq_eq_norm_sq]
    nlinarith [norm_nonneg x]
  have hg := (hasSum_geometric_of_norm_lt_one hn).mul_left ((starRingEnd ℂ) x ^ d)
  have e : ∀ j : ℕ, x ^ j * (starRingEnd ℂ) x ^ (j + d) = (starRingEnd ℂ) x ^ d * (Complex.normSq x : ℂ) ^ j := by
    intro j
    rw [← Complex.mul_conj, pow_add, mul_pow]; ring
  simp_rw [e]
  rwa [div_eq_mul_inv]

/-! ### Theorem 2: nearly indistinguishable scenes (Le Cam's two-point bound, finite observation space) -/

/-- Pointwise step: for any a, ‖a‖² + ‖a - u‖² ≥ ‖u‖²/2. -/
theorem two_point_pointwise {E : Type*} [NormedAddCommGroup E] (a u : E) :
    ‖u‖ ^ 2 / 2 ≤ ‖a‖ ^ 2 + ‖a - u‖ ^ 2 := by
  have tri : ‖u‖ ≤ ‖a‖ + ‖a - u‖ := by
    calc ‖u‖ = ‖a - (a - u)‖ := by congr 1; abel
      _ ≤ ‖a‖ + ‖a - u‖ := norm_sub_le _ _
  nlinarith [norm_nonneg u, norm_nonneg a, norm_nonneg (a - u), sq_nonneg (‖a‖ - ‖a - u‖)]

/-- Observations on a finite set Ω (e.g. 8-bit frames) with probability mass p under scene g and q under scene g + u;
any controller y : Ω → E. Then the worst of the two expected squared errors is at least ‖u‖²/4 · (1 - TV(p, q)),
with TV(p, q) = ½ Σ |p - q|. -/
theorem noisy_two_point {Ω E : Type*} [Fintype Ω] [NormedAddCommGroup E]
    (p q : Ω → ℝ) (hp0 : ∀ ω, 0 ≤ p ω) (hq0 : ∀ ω, 0 ≤ q ω) (hp : ∑ ω, p ω = 1) (hq : ∑ ω, q ω = 1)
    (y : Ω → E) (g u : E) :
    (1 - (∑ ω, |p ω - q ω|) / 2) * ‖u‖ ^ 2 / 4
      ≤ max (∑ ω, p ω * ‖y ω - g‖ ^ 2) (∑ ω, q ω * ‖y ω - (g + u)‖ ^ 2) := by
  set m : Ω → ℝ := fun ω => (p ω + q ω - |p ω - q ω|) / 2 with hm
  have hmp : ∀ ω, m ω ≤ p ω := fun ω => by
    simp only [hm]; linarith [neg_le_abs (p ω - q ω)]
  have hmq : ∀ ω, m ω ≤ q ω := fun ω => by
    simp only [hm]; linarith [le_abs_self (p ω - q ω)]
  have hm0 : ∀ ω, 0 ≤ m ω := fun ω => by
    have : |p ω - q ω| ≤ p ω + q ω := abs_sub_le_iff.mpr ⟨by linarith [hq0 ω], by linarith [hp0 ω]⟩
    simp only [hm]; linarith
  have hsum : ∑ ω, m ω = 1 - (∑ ω, |p ω - q ω|) / 2 := by
    have : ∑ ω, m ω = (∑ ω, p ω + ∑ ω, q ω - ∑ ω, |p ω - q ω|) / 2 := by
      rw [← Finset.sum_add_distrib, ← Finset.sum_sub_distrib, Finset.sum_div]
    rw [this, hp, hq]; ring
  have key : ∑ ω, m ω * (‖u‖ ^ 2 / 2)
      ≤ ∑ ω, p ω * ‖y ω - g‖ ^ 2 + ∑ ω, q ω * ‖y ω - (g + u)‖ ^ 2 := by
    rw [← Finset.sum_add_distrib]
    apply Finset.sum_le_sum
    intro ω _
    have h1 := two_point_pointwise (y ω - g) u
    have e : y ω - g - u = y ω - (g + u) := by abel
    rw [e] at h1
    have A := sq_nonneg ‖y ω - g‖
    have B := sq_nonneg ‖y ω - (g + u)‖
    nlinarith [mul_le_mul_of_nonneg_left h1 (hm0 ω), mul_le_mul_of_nonneg_right (hmp ω) A,
      mul_le_mul_of_nonneg_right (hmq ω) B]
  rw [← Finset.sum_mul, hsum] at key
  have hmax := add_le_add (le_max_left (∑ ω, p ω * ‖y ω - g‖ ^ 2) (∑ ω, q ω * ‖y ω - (g + u)‖ ^ 2))
    (le_max_right (∑ ω, p ω * ‖y ω - g‖ ^ 2) (∑ ω, q ω * ‖y ω - (g + u)‖ ^ 2))
  have e2 : (1 - (∑ ω, |p ω - q ω|) / 2) * ‖u‖ ^ 2 / 4
      = ((1 - (∑ ω, |p ω - q ω|) / 2) * (‖u‖ ^ 2 / 2)) / 2 := by ring
  rw [e2]
  linarith

/-- With identical observation laws (TV = 0) Theorem 2 is Theorem 1. -/
theorem noisy_two_point_identical {Ω E : Type*} [Fintype Ω] [NormedAddCommGroup E]
    (p : Ω → ℝ) (hp0 : ∀ ω, 0 ≤ p ω) (hp : ∑ ω, p ω = 1) (y : Ω → E) (g u : E) :
    ‖u‖ ^ 2 / 4 ≤ max (∑ ω, p ω * ‖y ω - g‖ ^ 2) (∑ ω, p ω * ‖y ω - (g + u)‖ ^ 2) := by
  have h := noisy_two_point p p hp0 hp0 hp hp y g u
  simpa using h

end TexFlux
