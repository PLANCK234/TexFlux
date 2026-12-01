/-
TexFlux — Proposition 6 (when does propagation reduce the error to the ground truth?).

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

/-! ### Additions of revision 4: statements made in the text of Prop. 6 and the estimator used in Table 4 -/

/-- The bracket of Prop. 6 is Re⟨b, g+b⟩: with b = βg + b⊥ and Re(ḡ b⊥) = 0,
Re(b̄ (g + b)) = β(1+β)|g|² + |b⊥|². -/
theorem bracket_eq_re_inner (β : ℝ) (g bp : ℂ) (horth : (starRingEnd ℂ g * bp).re = 0) :
    (starRingEnd ℂ ((β : ℂ) * g + bp) * (g + ((β : ℂ) * g + bp))).re
      = β * (1 + β) * Complex.normSq g + Complex.normSq bp := by
  simp only [map_add, map_mul, Complex.conj_ofReal, Complex.mul_re, Complex.mul_im, Complex.add_re, Complex.add_im,
    Complex.conj_re, Complex.conj_im, Complex.ofReal_re, Complex.ofReal_im, Complex.normSq_apply] at horth ⊢
  linear_combination (1 + 2 * β) * horth

/-- Λ < 0 requires -1 < β < 0 (for h ≤ 1, ρ ≤ 1, σ² ≥ 0). -/
theorem harm_requires_weak_texture {h β G P σ2 ρ : ℝ} (hh : h ≤ 1) (hρ : ρ ≤ 1) (hσ : 0 ≤ σ2)
    (hΛ : (1 - h) * (β * (1 + β) * G ^ 2 + P ^ 2) + (1 - ρ) * σ2 < 0) : -1 < β ∧ β < 0 := by
  by_contra hn
  have hβ : β ≤ -1 ∨ 0 ≤ β := by
    rcases not_and_or.mp hn with h1 | h1
    · left; linarith [not_lt.mp h1]
    · right; exact not_lt.mp h1
  have hb := harm_needs_weak_texture (G := G) (P := P) hh hβ
  nlinarith [mul_nonneg (sub_nonneg.mpr hρ) hσ]

/-- Kept random energy (relative to σ²) of AR(1) texture when the transport also attenuates it by a real h:
Prop. 5 with x = a h and z = a h ρ. -/
noncomputable def keptAtt (h ρ a : ℝ) : ℝ :=
  (1 - a) ^ 2 * (1 - (a * h * ρ) ^ 2) / ((1 - (a * h) ^ 2) * (1 - a * h * ρ) ^ 2)

/-- With h = 1 it is the exact-transport law (eq. ar1). -/
theorem keptAtt_one {a ρ : ℝ} (ha0 : 0 ≤ a) (ha1 : a < 1) (hρ : |ρ| < 1) :
    keptAtt 1 ρ a = (1 - a) * (1 + a * ρ) / ((1 + a) * (1 - a * ρ)) := by
  obtain ⟨hl, hu⟩ := abs_lt.mp hρ
  have h1 : 0 < 1 - a * ρ := by nlinarith
  have h2 : 0 < 1 - a ^ 2 := by nlinarith
  unfold keptAtt
  rw [div_eq_div_iff (by simp only [mul_one]; positivity) (by positivity)]
  ring

theorem keptAtt_zero (h ρ : ℝ) : keptAtt h ρ 0 = 1 := by simp [keptAtt]

theorem keptAtt_deriv (h ρ : ℝ) : HasDerivAt (keptAtt h ρ) (-2 * (1 - h * ρ)) 0 := by
  have hid : HasDerivAt (fun x : ℝ => x) 1 0 := hasDerivAt_id' 0
  have hn := ((hid.const_sub 1).pow 2).mul ((((hid.mul_const h).mul_const ρ).pow 2).const_sub 1)
  have hd := (((hid.mul_const h).pow 2).const_sub 1).mul ((((hid.mul_const h).mul_const ρ).const_sub 1).pow 2)
  have hq := hn.div hd (by simp)
  unfold keptAtt
  convert hq using 1
  norm_num; ring

/-- Prop. 6 with the random texture attenuated by h as well. -/
noncomputable def benefitFh (h β G P σ2 ρ a : ℝ) : ℝ :=
  (((1 - a) / (1 - a * h) - 1 + (1 - a) / (1 - a * h) * β) * G) ^ 2 + ((1 - a) / (1 - a * h) * P) ^ 2
    + σ2 * keptAtt h ρ a - (β ^ 2 * G ^ 2 + P ^ 2 + σ2)

theorem benefitFh_zero (h β G P σ2 ρ : ℝ) : benefitFh h β G P σ2 ρ 0 = 0 := by
  simp [benefitFh, keptAtt_zero]; ring

/-- The last term of Λ becomes (1 - hρ)σ². -/
theorem benefitFh_deriv (h β G P σ2 ρ : ℝ) :
    HasDerivAt (benefitFh h β G P σ2 ρ) (-2 * ((1 - h) * (β * (1 + β) * G ^ 2 + P ^ 2) + (1 - h * ρ) * σ2)) 0 := by
  have hid : HasDerivAt (fun x : ℝ => x) 1 0 := hasDerivAt_id' 0
  have hR : HasDerivAt (fun a : ℝ => (1 - a) / (1 - a * h)) ((-1 * (1 - 0 * h) - (1 - 0) * (-(1 * h))) / (1 - 0 * h) ^ 2) 0 :=
    (hid.const_sub 1).div ((hid.mul_const h).const_sub 1) (by simp)
  have hc := ((hR.sub_const 1).add (hR.mul_const β)).mul_const G
  have hsq := (hc.pow 2).add ((hR.mul_const P).pow 2)
  have hF := (hsq.add ((keptAtt_deriv h ρ).const_mul σ2)).sub_const (β ^ 2 * G ^ 2 + P ^ 2 + σ2)
  unfold benefitFh
  convert hF using 1
  norm_num; ring

theorem small_weight_helps_att {h β G P σ2 ρ : ℝ}
    (hc : 0 < (1 - h) * (β * (1 + β) * G ^ 2 + P ^ 2) + (1 - h * ρ) * σ2) :
    ∀ᶠ a in 𝓝[>] (0 : ℝ), benefitFh h β G P σ2 ρ a < 0 := by
  have hs := (benefitFh_deriv h β G P σ2 ρ).tendsto_slope_zero_right
  have hneg : -2 * ((1 - h) * (β * (1 + β) * G ^ 2 + P ^ 2) + (1 - h * ρ) * σ2) < 0 := by linarith
  filter_upwards [hs.eventually (gt_mem_nhds hneg), self_mem_nhdsWithin] with t ht tpos
  simp only [zero_add, benefitFh_zero, sub_zero, smul_eq_mul] at ht
  have tp : 0 < t := tpos
  have : benefitFh h β G P σ2 ρ t = t * (t⁻¹ * benefitFh h β G P σ2 ρ t) := by field_simp
  rw [this]; exact mul_neg_of_pos_of_neg tp ht

theorem small_weight_hurts_att {h β G P σ2 ρ : ℝ}
    (hc : (1 - h) * (β * (1 + β) * G ^ 2 + P ^ 2) + (1 - h * ρ) * σ2 < 0) :
    ∀ᶠ a in 𝓝[>] (0 : ℝ), 0 < benefitFh h β G P σ2 ρ a := by
  have hs := (benefitFh_deriv h β G P σ2 ρ).tendsto_slope_zero_right
  have hpos : 0 < -2 * ((1 - h) * (β * (1 + β) * G ^ 2 + P ^ 2) + (1 - h * ρ) * σ2) := by linarith
  filter_upwards [hs.eventually (lt_mem_nhds hpos), self_mem_nhdsWithin] with t ht tpos
  simp only [zero_add, benefitFh_zero, sub_zero, smul_eq_mul] at ht
  have tp : 0 < t := tpos
  have : benefitFh h β G P σ2 ρ t = t * (t⁻¹ * benefitFh h β G P σ2 ρ t) := by field_simp
  rw [this]; exact mul_pos tp ht

/-- The estimator of Table 4 recovers β: over the frequencies of a band, if the output is x = (1+β)g + b⊥ with b⊥
orthogonal to g, then Re⟨g, x⟩/‖g‖² - 1 = β. -/
theorem beta_estimator {ι : Type*} (s : Finset ι) (β : ℝ) (g bp x : ι → ℂ)
    (hx : ∀ i, x i = ((1 + β : ℝ) : ℂ) * g i + bp i)
    (horth : ∑ i ∈ s, (starRingEnd ℂ (g i) * bp i).re = 0)
    (hg : ∑ i ∈ s, Complex.normSq (g i) ≠ 0) :
    (∑ i ∈ s, (starRingEnd ℂ (g i) * x i).re) / (∑ i ∈ s, Complex.normSq (g i)) - 1 = β := by
  have e : ∀ i, (starRingEnd ℂ (g i) * x i).re
      = (1 + β) * Complex.normSq (g i) + (starRingEnd ℂ (g i) * bp i).re := by
    intro i
    rw [hx i]
    simp only [Complex.mul_re, Complex.mul_im, Complex.add_re, Complex.add_im, Complex.conj_re, Complex.conj_im,
      Complex.ofReal_re, Complex.ofReal_im, Complex.normSq_apply]
    ring
  rw [Finset.sum_congr rfl (fun i _ => e i), Finset.sum_add_distrib, ← Finset.mul_sum, horth, add_zero]
  field_simp
  ring

/-! ### The same statements in terms of γ = 1 + β, the share of the true texture that the coherent output reproduces
(coherent output g + b = γ g + b⊥). The paper states Prop. 4 and Table 2 in γ. -/

theorem gamma_estimator {ι : Type*} (s : Finset ι) (γ : ℝ) (g bp x : ι → ℂ)
    (hx : ∀ i, x i = (γ : ℂ) * g i + bp i)
    (horth : ∑ i ∈ s, (starRingEnd ℂ (g i) * bp i).re = 0)
    (hg : ∑ i ∈ s, Complex.normSq (g i) ≠ 0) :
    (∑ i ∈ s, (starRingEnd ℂ (g i) * x i).re) / (∑ i ∈ s, Complex.normSq (g i)) = γ := by
  have h := beta_estimator s (γ - 1) g bp x (fun i => by rw [hx i]; push_cast; ring) horth hg
  linarith

theorem bracket_gamma (γ : ℝ) (g bp : ℂ) (horth : (starRingEnd ℂ g * bp).re = 0) :
    (starRingEnd ℂ (((γ - 1 : ℝ) : ℂ) * g + bp) * (g + (((γ - 1 : ℝ) : ℂ) * g + bp))).re
      = γ * (γ - 1) * Complex.normSq g + Complex.normSq bp := by
  rw [bracket_eq_re_inner (γ - 1) g bp horth]; ring

lemma gamma_bracket_eq (γ G P : ℝ) :
    (γ - 1) * (1 + (γ - 1)) * G ^ 2 + P ^ 2 = γ * (γ - 1) * G ^ 2 + P ^ 2 := by ring

theorem small_weight_helps_gamma {h γ G P σ2 ρ : ℝ}
    (hc : 0 < (1 - h) * (γ * (γ - 1) * G ^ 2 + P ^ 2) + (1 - ρ) * σ2) :
    ∀ᶠ a in 𝓝[>] (0 : ℝ), benefitF h (γ - 1) G P σ2 ρ a < 0 :=
  small_weight_helps (by rw [gamma_bracket_eq]; exact hc)

theorem small_weight_hurts_gamma {h γ G P σ2 ρ : ℝ}
    (hc : (1 - h) * (γ * (γ - 1) * G ^ 2 + P ^ 2) + (1 - ρ) * σ2 < 0) :
    ∀ᶠ a in 𝓝[>] (0 : ℝ), 0 < benefitF h (γ - 1) G P σ2 ρ a :=
  small_weight_hurts (by rw [gamma_bracket_eq]; exact hc)

theorem small_weight_helps_att_gamma {h γ G P σ2 ρ : ℝ}
    (hc : 0 < (1 - h) * (γ * (γ - 1) * G ^ 2 + P ^ 2) + (1 - h * ρ) * σ2) :
    ∀ᶠ a in 𝓝[>] (0 : ℝ), benefitFh h (γ - 1) G P σ2 ρ a < 0 :=
  small_weight_helps_att (by rw [gamma_bracket_eq]; exact hc)

theorem small_weight_hurts_att_gamma {h γ G P σ2 ρ : ℝ}
    (hc : (1 - h) * (γ * (γ - 1) * G ^ 2 + P ^ 2) + (1 - h * ρ) * σ2 < 0) :
    ∀ᶠ a in 𝓝[>] (0 : ℝ), 0 < benefitFh h (γ - 1) G P σ2 ρ a :=
  small_weight_hurts_att (by rw [gamma_bracket_eq]; exact hc)

/-- Λ < 0 requires 0 < γ < 1: harm needs a generator that reproduces part, but not all, of the true texture. -/
theorem harm_requires_partial_texture {h γ G P σ2 ρ : ℝ} (hh : h ≤ 1) (hρ : ρ ≤ 1) (hσ : 0 ≤ σ2)
    (hΛ : (1 - h) * (γ * (γ - 1) * G ^ 2 + P ^ 2) + (1 - ρ) * σ2 < 0) : 0 < γ ∧ γ < 1 := by
  have hb := harm_requires_weak_texture (β := γ - 1) (G := G) (P := P) hh hρ hσ (by rw [gamma_bracket_eq]; exact hΛ)
  constructor <;> linarith [hb.1, hb.2]

end TexFlux
