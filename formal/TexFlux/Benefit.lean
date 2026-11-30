/-
TexFlux — Proposition 7 (when does propagation reduce the error to the ground truth?).

Per frequency, scene-aligned: x_t = g + b + n_t (true texture g, persistent generator bias b, zero-mean random texture n_t).
The steady output is R(g + b) + ν_t, so its error to the truth is (R-1)g + Rb + ν_t.
  * `mse_split`: E|error|² = |(R-1)g + Rb|² + E|ν|² when ν has zero mean.
  * `exact_transport_never_hurts`: with exact transport (R = 1) and AR(1) texture, recursion never increases the error.
  * `small_weight_helps` / `small_weight_hurts`: single frequency, real transport amplitude h, bias b = βg + b⊥ (b⊥ ⟂ g,
    |g| = G, |b⊥| = P), noise variance σ², lag-1 correlation ρ: for small a > 0 propagation lowers the ground-truth error iff
        (1-h) (β(1+β) G² + P²) + (1-ρ) σ² > 0      [β(1+β)G² + P² = Re⟨b, g+b⟩],
    and raises it if the sign is reversed — possible only when -1 < β < 0 (generated texture weaker than the truth), the
    orthogonal hallucination is small, and the random texture is weak or strongly correlated in time.
-/
import Mathlib
import TexFlux.Averaging

open Filter Topology

namespace TexFlux

theorem mse_split {Ω : Type*} [Fintype Ω] (p : Ω → ℝ) (hp : ∑ ω, p ω = 1) (R g b : ℂ) (M : Ω → ℂ)
    (h0 : ∑ ω, (p ω : ℂ) * M ω = 0) :
    ∑ ω, p ω * Complex.normSq (R * (g + b) + M ω - g)
      = Complex.normSq ((R - 1) * g + R * b) + ∑ ω, p ω * Complex.normSq (M ω) := by
  have e : ∀ ω, R * (g + b) + M ω - g = ((R - 1) * g + R * b) + M ω := fun ω => by ring
  simp_rw [e]
  exact energy_split p hp _ M h0

/-- With exact transport the coherent part is untouched and the random part only shrinks (ρ < 1): E(a) ≤ E(0). -/
theorem exact_transport_never_hurts {a ρ : ℝ} (ha0 : 0 ≤ a) (ha1 : a < 1) (hρ : |ρ| < 1) :
    (1 - a) * (1 + a * ρ) / ((1 + a) * (1 - a * ρ)) ≤ 1 := by
  obtain ⟨hl, hu⟩ := abs_lt.mp hρ
  have h1 : 0 < 1 - a * ρ := by nlinarith
  rw [div_le_one (by positivity)]
  nlinarith

/-- Ground-truth error minus the no-propagation error, single frequency: parallel part ((R-1) + Rβ)G, orthogonal part R·P
(Pythagoras: the two are orthogonal), random part σ²·V(a)/σ². -/
noncomputable def benefitF (h β G P σ2 ρ a : ℝ) : ℝ :=
  (((1 - a) / (1 - a * h) - 1 + (1 - a) / (1 - a * h) * β) * G) ^ 2 + ((1 - a) / (1 - a * h) * P) ^ 2
    + σ2 * ((1 - a) * (1 + a * ρ) / ((1 + a) * (1 - a * ρ))) - (β ^ 2 * G ^ 2 + P ^ 2 + σ2)

theorem benefitF_zero (h β G P σ2 ρ : ℝ) : benefitF h β G P σ2 ρ 0 = 0 := by
  simp [benefitF]; ring

theorem benefitF_deriv (h β G P σ2 ρ : ℝ) :
    HasDerivAt (benefitF h β G P σ2 ρ) (-2 * ((1 - h) * (β * (1 + β) * G ^ 2 + P ^ 2) + (1 - ρ) * σ2)) 0 := by
  have hid : HasDerivAt (fun x : ℝ => x) 1 0 := hasDerivAt_id' 0
  have hR : HasDerivAt (fun a : ℝ => (1 - a) / (1 - a * h)) ((-1 * (1 - 0 * h) - (1 - 0) * (-(1 * h))) / (1 - 0 * h) ^ 2) 0 :=
    (hid.const_sub 1).div ((hid.mul_const h).const_sub 1) (by simp)
  have hc := ((hR.sub_const 1).add (hR.mul_const β)).mul_const G
  have hsq := (hc.pow 2).add ((hR.mul_const P).pow 2)
  have hnum := (hid.const_sub 1).mul ((hid.mul_const ρ).const_add 1)
  have hden := (hid.const_add 1).mul ((hid.mul_const ρ).const_sub 1)
  have hphi := (hnum.div hden (by simp)).const_mul σ2
  have hF := (hsq.add hphi).sub_const (β ^ 2 * G ^ 2 + P ^ 2 + σ2)
  unfold benefitF
  convert hF using 1
  norm_num; ring

theorem small_weight_helps {h β G P σ2 ρ : ℝ} (hc : 0 < (1 - h) * (β * (1 + β) * G ^ 2 + P ^ 2) + (1 - ρ) * σ2) :
    ∀ᶠ a in 𝓝[>] (0 : ℝ), benefitF h β G P σ2 ρ a < 0 := by
  have hs := (benefitF_deriv h β G P σ2 ρ).tendsto_slope_zero_right
  have hneg : -2 * ((1 - h) * (β * (1 + β) * G ^ 2 + P ^ 2) + (1 - ρ) * σ2) < 0 := by linarith
  filter_upwards [hs.eventually (gt_mem_nhds hneg), self_mem_nhdsWithin] with t ht tpos
  simp only [zero_add, benefitF_zero, sub_zero, smul_eq_mul] at ht
  have tp : 0 < t := tpos
  have : benefitF h β G P σ2 ρ t = t * (t⁻¹ * benefitF h β G P σ2 ρ t) := by field_simp
  rw [this]; exact mul_neg_of_pos_of_neg tp ht

theorem small_weight_hurts {h β G P σ2 ρ : ℝ} (hc : (1 - h) * (β * (1 + β) * G ^ 2 + P ^ 2) + (1 - ρ) * σ2 < 0) :
    ∀ᶠ a in 𝓝[>] (0 : ℝ), 0 < benefitF h β G P σ2 ρ a := by
  have hs := (benefitF_deriv h β G P σ2 ρ).tendsto_slope_zero_right
  have hpos : 0 < -2 * ((1 - h) * (β * (1 + β) * G ^ 2 + P ^ 2) + (1 - ρ) * σ2) := by linarith
  filter_upwards [hs.eventually (lt_mem_nhds hpos), self_mem_nhdsWithin] with t ht tpos
  simp only [zero_add, benefitF_zero, sub_zero, smul_eq_mul] at ht
  have tp : 0 < t := tpos
  have : benefitF h β G P σ2 ρ t = t * (t⁻¹ * benefitF h β G P σ2 ρ t) := by field_simp
  rw [this]; exact mul_pos tp ht

/-- Harm needs -1 < β < 0: outside that range the bias term (1-h)(β(1+β)G² + P²) is non-negative. -/
theorem harm_needs_weak_texture {h β G P : ℝ} (hh : h ≤ 1) (hβ : β ≤ -1 ∨ 0 ≤ β) :
    0 ≤ (1 - h) * (β * (1 + β) * G ^ 2 + P ^ 2) := by
  have h1 : 0 ≤ 1 - h := by linarith
  have hb : 0 ≤ β * (1 + β) := by rcases hβ with hβ | hβ <;> nlinarith
  exact mul_nonneg h1 (by nlinarith [mul_nonneg hb (sq_nonneg G), sq_nonneg P])

end TexFlux
