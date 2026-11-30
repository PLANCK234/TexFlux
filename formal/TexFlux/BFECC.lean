/-
TexFlux — Proposition 3 (BFECC under uniform translation), corrected version.

Paper statement (corrected after review):
  * the BFECC multiplier is  B = H (3 - |H|^2) / 2;
  * with f(r) = r (3 - r^2) / 2 we have |B| = |f(|H|)|;
  * for 0 ≤ r ≤ 2: |f(r)| ≤ 1, with equality iff r ∈ {1, 2};
  * 1 - f(r) = (1 - r)^2 (2 + r) / 2, and f(1 - ε) = 1 - 3ε²/2 + ε³/2 (amplitude error O(ε²));
  * phase: arg B = arg H when 0 < |H| < √3; the factor changes sign at |H| = √3 (phase flip by π for √3 < |H| ≤ 2).
The earlier draft claimed equality only at r = 1 and unconditional phase preservation; both are false (r = 2, r > √3).
-/
import Mathlib

open Complex

namespace TexFlux

/-- Amplitude map of BFECC. -/
noncomputable def f (r : ℝ) : ℝ := r * (3 - r ^ 2) / 2

/-- The BFECC multiplier: H (1 + (1 - conj H * H) / 2) = H (3 - |H|²) / 2. -/
theorem bfecc_multiplier (H : ℂ) :
    H * (1 + (1 - (starRingEnd ℂ) H * H) / 2) = H * ((3 - (‖H‖ ^ 2 : ℝ)) / 2 : ℝ) := by
  have h : (starRingEnd ℂ) H * H = ((‖H‖ ^ 2 : ℝ) : ℂ) := by
    rw [mul_comm, Complex.mul_conj, Complex.normSq_eq_norm_sq]
  rw [h]; push_cast; ring

theorem one_sub_f (r : ℝ) : 1 - f r = (1 - r) ^ 2 * (2 + r) / 2 := by unfold f; ring

theorem one_add_f (r : ℝ) : 1 + f r = (r + 1) ^ 2 * (2 - r) / 2 := by unfold f; ring

/-- Amplitude error is second order: f(1 - ε) = 1 - (3/2) ε² + (1/2) ε³. -/
theorem f_one_sub (ε : ℝ) : f (1 - ε) = 1 - 3 / 2 * ε ^ 2 + 1 / 2 * ε ^ 3 := by unfold f; ring

theorem f_le_one {r : ℝ} (hr : -2 ≤ r) : f r ≤ 1 := by
  have := one_sub_f r
  nlinarith [sq_nonneg (1 - r)]

theorem neg_one_le_f {r : ℝ} (hr : r ≤ 2) : -1 ≤ f r := by
  have := one_add_f r
  nlinarith [sq_nonneg (r + 1)]

/-- Never amplifies: |f r| ≤ 1 on [-2, 2]. -/
theorem abs_f_le_one {r : ℝ} (h0 : -2 ≤ r) (h2 : r ≤ 2) : |f r| ≤ 1 :=
  abs_le.mpr ⟨neg_one_le_f h2, f_le_one h0⟩

/-- Equality case (corrected): on [0, 2], |f r| = 1 iff r = 1 or r = 2. -/
theorem abs_f_eq_one_iff {r : ℝ} (h0 : 0 ≤ r) (h2 : r ≤ 2) : |f r| = 1 ↔ r = 1 ∨ r = 2 := by
  constructor
  · intro h
    rcases abs_eq (zero_le_one) |>.mp h with h1 | h1
    · left
      have e := one_sub_f r
      rw [h1, sub_self] at e
      have : (1 - r) ^ 2 * (2 + r) = 0 := by linarith
      rcases mul_eq_zero.mp this with h3 | h3
      · have := pow_eq_zero_iff (n := 2) (by norm_num) |>.mp h3; linarith
      · linarith
    · right
      have e := one_add_f r
      rw [h1] at e
      have : (r + 1) ^ 2 * (2 - r) = 0 := by linarith
      rcases mul_eq_zero.mp this with h3 | h3
      · have := pow_eq_zero_iff (n := 2) (by norm_num) |>.mp h3; linarith
      · linarith
  · rintro (rfl | rfl) <;> norm_num [f]

/-- The phase-preserving range: f r > 0 for 0 < r < √3. -/
theorem f_pos {r : ℝ} (h0 : 0 < r) (h3 : r < Real.sqrt 3) : 0 < f r := by
  have hr2 : r ^ 2 < 3 := by
    have := Real.sq_sqrt (show (0 : ℝ) ≤ 3 by norm_num)
    nlinarith [Real.sqrt_nonneg 3]
  unfold f; positivity

/-- Beyond √3 the factor is negative: the phase flips by π (counter-example to the draft's claim). -/
theorem f_neg {r : ℝ} (h3 : Real.sqrt 3 < r) : f r < 0 := by
  have hs : 0 ≤ Real.sqrt 3 := Real.sqrt_nonneg 3
  have hr2 : 3 < r ^ 2 := by
    have := Real.sq_sqrt (show (0 : ℝ) ≤ 3 by norm_num)
    nlinarith
  unfold f
  have : r * (3 - r ^ 2) < 0 := mul_neg_of_pos_of_neg (by linarith) (by linarith)
  linarith

/-- |B| = |f(|H|)|. -/
theorem norm_bfecc (H : ℂ) : ‖H * ((3 - (‖H‖ ^ 2 : ℝ)) / 2 : ℝ)‖ = |f ‖H‖| := by
  rw [norm_mul, Complex.norm_real, Real.norm_eq_abs, f, abs_div, abs_div, abs_mul, abs_norm]
  ring

/-- Phase preservation, exactly where it holds: if 0 < |H| < √3 then arg B = arg H. -/
theorem arg_bfecc {H : ℂ} (h3 : ‖H‖ < Real.sqrt 3) :
    Complex.arg (H * ((3 - (‖H‖ ^ 2 : ℝ)) / 2 : ℝ)) = Complex.arg H := by
  have hpos : 0 < (3 - ‖H‖ ^ 2) / 2 := by
    have := Real.sq_sqrt (show (0 : ℝ) ≤ 3 by norm_num)
    nlinarith [norm_nonneg H, Real.sqrt_nonneg 3]
  rw [mul_comm]
  exact Complex.arg_ofReal_mul hpos H

/-- Backward interpolation with a symmetric kernel (taps mirrored, same real weights) has the conjugate response. -/
theorem backward_response_conj {ι : Type*} (S : Finset ι) (w k : ι → ℝ) (ω : ℝ) :
    (∑ j ∈ S, (w j : ℂ) * Complex.exp ((ω * k j : ℝ) * I)) =
      (starRingEnd ℂ) (∑ j ∈ S, (w j : ℂ) * Complex.exp (-((ω * k j : ℝ) * I))) := by
  rw [map_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [map_mul, Complex.conj_ofReal, ← Complex.exp_conj]
  congr 2
  rw [map_neg, map_mul, Complex.conj_ofReal, Complex.conj_I]; ring

end TexFlux
