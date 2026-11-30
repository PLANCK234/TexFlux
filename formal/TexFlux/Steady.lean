/-
TexFlux — Proposition 1 (recursive steady state), its general amplitude/phase form, and the joint spatio-temporal response.

Per spatial frequency (uniform translation, periodic grid) the recursion s_t = (1-a) x_t + a T s_{t-1} acts on the response
relative to the exact translation as  r_{t+1} = (1-a) + z r_t,  r_0 = 1,  z = a Ĥ(ω).
-/
import Mathlib

open Complex Filter Topology

namespace TexFlux

/-- Relative response after t steps. -/
noncomputable def resp (a z : ℂ) : ℕ → ℂ
  | 0 => 1
  | t + 1 => (1 - a) + z * resp a z t

/-- **Prop. 1, finite t:** r_t = (1-a) Σ_{k<t} z^k + z^t. -/
theorem resp_eq (a z : ℂ) (t : ℕ) : resp a z t = (1 - a) * ∑ k ∈ Finset.range t, z ^ k + z ^ t := by
  induction t with
  | zero => simp [resp]
  | succ n ih =>
    rw [resp, ih, Finset.sum_range_succ', Finset.mul_sum, mul_add, Finset.mul_sum]
    simp only [pow_succ, pow_zero]
    rw [show (1 - a) * (∑ i ∈ Finset.range n, z ^ i * z + 1) + z ^ n * z
        = (1 - a) + ((1 - a) * ∑ i ∈ Finset.range n, z ^ i * z + z ^ n * z) by ring]
    congr 1
    rw [mul_comm z (z ^ n)]
    congr 1
    rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring

/-- **Prop. 1, steady state:** for |z| < 1, r_t → R = (1-a)/(1-z). -/
theorem resp_tendsto (a z : ℂ) (hz : ‖z‖ < 1) :
    Tendsto (resp a z) atTop (𝓝 ((1 - a) / (1 - z))) := by
  have hs : Tendsto (fun t => ∑ k ∈ Finset.range t, z ^ k) atTop (𝓝 (1 - z)⁻¹) :=
    (hasSum_geometric_of_norm_lt_one hz).tendsto_sum_nat
  have hp : Tendsto (fun t : ℕ => z ^ t) atTop (𝓝 0) := tendsto_pow_atTop_nhds_zero_of_norm_lt_one hz
  have h := (hs.const_mul (1 - a)).add hp
  rw [add_zero, ← div_eq_mul_inv] at h
  refine h.congr fun t => ?_
  rw [resp_eq]

/-- Rewriting R with κ = a/(1-a):  (1-a)/(1-aH) = 1/(1 + κ(1-H)). With 1-H = δ(1-δ)ω²/2 + O(|ω|³) (Interp.lean) this is the
"Gaussian blur of variance κ δ(1-δ)" statement to second order. -/
theorem steady_kappa (a H : ℂ) (ha : a ≠ 1) (_hH : 1 - a * H ≠ 0) :
    (1 - a) / (1 - a * H) = 1 / (1 + a / (1 - a) * (1 - H)) := by
  have h1 : (1 - a) ≠ 0 := sub_ne_zero.mpr (Ne.symm ha)
  have h2 : 1 + a / (1 - a) * (1 - H) = (1 - a * H) / (1 - a) := by field_simp; ring
  rw [h2, one_div_div]

/-- **General steady-state magnitude** (review item 2.4): with Ĥ = q e^{iφ} (amplitude q, phase error φ),
  |1 - a Ĥ|² = 1 - 2aq cos φ + a²q², hence |R|² = (1-a)² / (1 - 2aq cos φ + a²q²). -/
theorem normSq_one_sub (a q φ : ℝ) :
    Complex.normSq (1 - (a : ℂ) * (q * Complex.exp (↑φ * I))) = 1 - 2 * a * q * Real.cos φ + a ^ 2 * q ^ 2 := by
  rw [Complex.normSq_apply]
  simp only [Complex.sub_re, Complex.sub_im, Complex.one_re, Complex.one_im, Complex.mul_re, Complex.mul_im,
    Complex.ofReal_re, Complex.ofReal_im, Complex.exp_ofReal_mul_I_re, Complex.exp_ofReal_mul_I_im]
  have := Real.sin_sq_add_cos_sq φ
  linear_combination (a ^ 2 * q ^ 2) * this

/-- Pure dispersion (q = 1, the OGWM case λ ∈ {0,1}): the steady state still loses coherent energy unless cos(ωe) = 1. -/
theorem dispersion_dissipates {a θ : ℝ} (ha0 : 0 < a) (ha1 : a < 1) (hθ : Real.cos θ < 1) :
    (1 - a) ^ 2 / (1 - 2 * a * 1 * Real.cos θ + a ^ 2 * 1 ^ 2) < 1 := by
  have hden : 0 < 1 - 2 * a * 1 * Real.cos θ + a ^ 2 * 1 ^ 2 := by nlinarith [Real.cos_le_one θ]
  rw [div_lt_one hden]; nlinarith

/-- Small-angle form of the dispersion: |e^{ix} - 1 - ix| ≤ x² for |x| ≤ 1, so 1 - e^{iωe} = -iωe + O(ω²) and
R = 1/(1 + κ(1 - e^{iωe})) ≈ 1/(1 - iκωe): a lag of κe pixels to first order. -/
theorem exp_I_sub_one_sub {x : ℝ} (hx : |x| ≤ 1) : ‖Complex.exp (↑x * I) - 1 - ↑x * I‖ ≤ x ^ 2 := by
  have hn : ‖(↑x * I : ℂ)‖ = |x| := by simp
  have := Complex.norm_exp_sub_one_sub_id_le (x := ↑x * I) (by rw [hn]; exact hx)
  rw [hn, sq_abs] at this; exact this

/-- **Joint spatio-temporal response** (review item 2.1): for the input component e^{iνt} (temporal frequency ν) the
recursion S_t = aĤ S_{t-1} + (1-a) X_t is solved by S_t = G e^{iνt} with G(ω,ν) = (1-a)/(1 - aĤ e^{-iν}). -/
theorem joint_response (a H : ℂ) (ν : ℝ) (hden : 1 - a * H * Complex.exp (-(↑ν * I)) ≠ 0) (t : ℤ) :
    (1 - a) / (1 - a * H * Complex.exp (-(↑ν * I))) * Complex.exp (↑(ν * t) * I)
      = a * H * ((1 - a) / (1 - a * H * Complex.exp (-(↑ν * I))) * Complex.exp (↑(ν * (t - 1)) * I))
        + (1 - a) * Complex.exp (↑(ν * t) * I) := by
  have e : Complex.exp (↑(ν * (t - 1)) * I) = Complex.exp (↑(ν * t) * I) * Complex.exp (-(↑ν * I)) := by
    rw [← Complex.exp_add]; congr 1; push_cast; ring
  rw [e]
  field_simp
  ring

/-- Uniqueness of the steady state: two solutions of the same recursion differ by (aĤ)^t times their initial difference. -/
theorem recursion_difference (z : ℂ) (u v : ℕ → ℂ) (x : ℕ → ℂ) (a : ℂ)
    (hu : ∀ t, u (t + 1) = z * u t + (1 - a) * x (t + 1)) (hv : ∀ t, v (t + 1) = z * v t + (1 - a) * x (t + 1)) (t : ℕ) :
    u t - v t = z ^ t * (u 0 - v 0) := by
  induction t with
  | zero => simp
  | succ n ih => rw [hu, hv, pow_succ]; linear_combination z * ih

end TexFlux
