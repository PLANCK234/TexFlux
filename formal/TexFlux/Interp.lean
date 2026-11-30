/-
TexFlux — interpolation responses (Lemma 1, the low-frequency form used in Prop. 1, and the facts about OpenCV's cubic kernel).

Conventions: sampling at n - δ (content moved by +δ), taps f[n-k] with weight w_k(δ);
two-tap (bilinear) response  H = (1-δ) + δ e^{-iω};  relative response  Ĥ = H e^{iωδ}.
-/
import Mathlib

open Complex

namespace TexFlux

lemma exp_neg_mul_I_re (ω : ℝ) : (Complex.exp (-(↑ω * I))).re = Real.cos ω := by
  rw [show -(↑ω * I) = ((-ω : ℝ) : ℂ) * I by push_cast; ring, Complex.exp_ofReal_mul_I_re, Real.cos_neg]

lemma exp_neg_mul_I_im (ω : ℝ) : (Complex.exp (-(↑ω * I))).im = -Real.sin ω := by
  rw [show -(↑ω * I) = ((-ω : ℝ) : ℂ) * I by push_cast; ring, Complex.exp_ofReal_mul_I_im, Real.sin_neg]

lemma one_sub_cos_eq (ω : ℝ) : 1 - Real.cos ω = 2 * Real.sin (ω / 2) ^ 2 := by
  have h := Real.cos_two_mul (ω / 2)
  rw [show 2 * (ω / 2) = ω by ring] at h
  have h2 := Real.sin_sq_add_cos_sq (ω / 2)
  linarith

/-- Two-tap interpolator with far-neighbour weight `l` (bilinear: l = δ; OGWM: l = λ(r)). -/
noncomputable def twoTap (l ω : ℝ) : ℂ := (1 - l : ℂ) + l * Complex.exp (-(↑ω * I))

/-- **Lemma 1** (bilinear / any two-tap interpolator): |H|² = 1 - 4 l (1-l) sin²(ω/2). -/
theorem twoTap_normSq (l ω : ℝ) :
    Complex.normSq (twoTap l ω) = 1 - 4 * l * (1 - l) * Real.sin (ω / 2) ^ 2 := by
  have hre : (twoTap l ω).re = (1 - l) + l * Real.cos ω := by
    simp [twoTap, Complex.mul_re, exp_neg_mul_I_re, exp_neg_mul_I_im]
  have him : (twoTap l ω).im = -(l * Real.sin ω) := by
    simp [twoTap, Complex.mul_im, exp_neg_mul_I_re, exp_neg_mul_I_im]
  rw [Complex.normSq_apply, hre, him]
  have hc := one_sub_cos_eq ω
  have hp := Real.sin_sq_add_cos_sq ω
  linear_combination l ^ 2 * hp - 2 * l * (1 - l) * hc

/-- Multiplying by the exact-shift phase does not change the magnitude: |Ĥ| = |H|. -/
theorem normSq_rel (H : ℂ) (θ : ℝ) : Complex.normSq (H * Complex.exp (↑θ * I)) = Complex.normSq H := by
  rw [Complex.normSq_mul, Complex.normSq_eq_norm_sq (Complex.exp _), Complex.norm_exp_ofReal_mul_I]; ring

/-- Real and imaginary parts of the relative bilinear response Ĥ = H e^{iωδ}. -/
theorem rel_re (δ ω : ℝ) :
    (twoTap δ ω * Complex.exp (↑(ω * δ) * I)).re = (1 - δ) * Real.cos (ω * δ) + δ * Real.cos (ω * (1 - δ)) := by
  have e1 : twoTap δ ω * Complex.exp (↑(ω * δ) * I) =
      (1 - δ : ℂ) * Complex.exp (↑(ω * δ) * I) + δ * Complex.exp (↑(-(ω * (1 - δ))) * I) := by
    unfold twoTap
    rw [add_mul, mul_assoc, ← Complex.exp_add]; congr 3; push_cast; ring
  rw [e1]
  simp only [Complex.add_re, Complex.mul_re, Complex.exp_ofReal_mul_I_re, Complex.exp_ofReal_mul_I_im,
    Complex.sub_re, Complex.sub_im, Complex.one_re, Complex.one_im, Complex.ofReal_re, Complex.ofReal_im]
  rw [Real.cos_neg]; ring

theorem rel_im (δ ω : ℝ) :
    (twoTap δ ω * Complex.exp (↑(ω * δ) * I)).im = (1 - δ) * Real.sin (ω * δ) - δ * Real.sin (ω * (1 - δ)) := by
  have e1 : twoTap δ ω * Complex.exp (↑(ω * δ) * I) =
      (1 - δ : ℂ) * Complex.exp (↑(ω * δ) * I) + δ * Complex.exp (↑(-(ω * (1 - δ))) * I) := by
    unfold twoTap
    rw [add_mul, mul_assoc, ← Complex.exp_add]; congr 3; push_cast; ring
  rw [e1]
  simp only [Complex.add_im, Complex.mul_im, Complex.exp_ofReal_mul_I_re, Complex.exp_ofReal_mul_I_im,
    Complex.sub_re, Complex.sub_im, Complex.one_re, Complex.one_im, Complex.ofReal_re, Complex.ofReal_im]
  rw [Real.sin_neg]; ring

lemma abs_comb {δ e1 e2 : ℝ} (h0 : 0 ≤ δ) (h1 : δ ≤ 1) :
    |(1 - δ) * e1 + δ * e2| ≤ (1 - δ) * |e1| + δ * |e2| := by
  calc |(1 - δ) * e1 + δ * e2| ≤ |(1 - δ) * e1| + |δ * e2| := abs_add_le _ _
    _ = (1 - δ) * |e1| + δ * |e2| := by
      rw [abs_mul, abs_mul, abs_of_nonneg (by linarith : (0:ℝ) ≤ 1 - δ), abs_of_nonneg h0]

/-- **Low-frequency form, real part** (rigorous version of "R ≈ Gaussian blur"): for 0 ≤ δ ≤ 1, |ω| ≤ 1,
  |(1 - Re Ĥ) - δ(1-δ) ω²/2| ≤ (5/96) δ(1-δ) ω⁴. -/
theorem rel_re_lowfreq {δ ω : ℝ} (h0 : 0 ≤ δ) (h1 : δ ≤ 1) (hω : |ω| ≤ 1) :
    |(1 - ((1 - δ) * Real.cos (ω * δ) + δ * Real.cos (ω * (1 - δ)))) - δ * (1 - δ) * ω ^ 2 / 2|
      ≤ 5 / 96 * (δ * (1 - δ)) * ω ^ 4 := by
  have h1' : (0:ℝ) ≤ 1 - δ := by linarith
  have ha : |ω * δ| ≤ 1 := by rw [abs_mul, abs_of_nonneg h0]; nlinarith [abs_nonneg ω]
  have hb : |ω * (1 - δ)| ≤ 1 := by rw [abs_mul, abs_of_nonneg h1']; nlinarith [abs_nonneg ω]
  have c1 := Real.cos_bound ha
  have c2 := Real.cos_bound hb
  have q1 : |ω * δ| ^ 4 = ω ^ 4 * δ ^ 4 := by rw [pow_abs, abs_of_nonneg (by positivity)]; ring
  have q2 : |ω * (1 - δ)| ^ 4 = ω ^ 4 * (1 - δ) ^ 4 := by rw [pow_abs, abs_of_nonneg (by positivity)]; ring
  rw [q1] at c1; rw [q2] at c2
  have key : (1 - ((1 - δ) * Real.cos (ω * δ) + δ * Real.cos (ω * (1 - δ)))) - δ * (1 - δ) * ω ^ 2 / 2
      = -((1 - δ) * (Real.cos (ω * δ) - (1 - (ω * δ) ^ 2 / 2)) + δ * (Real.cos (ω * (1 - δ)) - (1 - (ω * (1 - δ)) ^ 2 / 2))) := by
    ring
  rw [key, abs_neg]
  refine (abs_comb h0 h1).trans ?_
  have e : (1 - δ) * (ω ^ 4 * δ ^ 4 * (5 / 96)) + δ * (ω ^ 4 * (1 - δ) ^ 4 * (5 / 96))
      = 5 / 96 * (δ * (1 - δ)) * ω ^ 4 * (1 - 3 * (δ * (1 - δ))) := by ring
  have hd : 0 ≤ δ * (1 - δ) := mul_nonneg h0 h1'
  have hw : 0 ≤ ω ^ 4 := by positivity
  calc (1 - δ) * |Real.cos (ω * δ) - (1 - (ω * δ) ^ 2 / 2)| + δ * |Real.cos (ω * (1 - δ)) - (1 - (ω * (1 - δ)) ^ 2 / 2)|
      ≤ (1 - δ) * (ω ^ 4 * δ ^ 4 * (5 / 96)) + δ * (ω ^ 4 * (1 - δ) ^ 4 * (5 / 96)) := by
        gcongr
    _ = 5 / 96 * (δ * (1 - δ)) * ω ^ 4 * (1 - 3 * (δ * (1 - δ))) := e
    _ ≤ 5 / 96 * (δ * (1 - δ)) * ω ^ 4 := by
        have : 0 ≤ 5 / 96 * (δ * (1 - δ)) * ω ^ 4 := by positivity
        nlinarith

/-- **Low-frequency form, imaginary part**: |Im Ĥ - δ(1-δ)(1-2δ) ω³/6| ≤ δ(1-δ) |ω|⁵/100 for |ω| ≤ 1.
Together with the real part: 1 - Ĥ = δ(1-δ) ω²/2 + O(|ω|³), so R = 1/(1 + κ(1 - Ĥ)) agrees to second order with a Gaussian
blur of variance κ δ(1-δ), κ = a/(1-a) (the interpolation term of Yang et al. 2009 with α = 1 - a). -/
theorem rel_im_lowfreq {δ ω : ℝ} (h0 : 0 ≤ δ) (h1 : δ ≤ 1) (hω : |ω| ≤ 1) :
    |((1 - δ) * Real.sin (ω * δ) - δ * Real.sin (ω * (1 - δ))) - δ * (1 - δ) * (1 - 2 * δ) * ω ^ 3 / 6|
      ≤ δ * (1 - δ) * |ω| ^ 5 / 100 := by
  have h1' : (0:ℝ) ≤ 1 - δ := by linarith
  have ha : |ω * δ| ≤ 1 := by rw [abs_mul, abs_of_nonneg h0]; nlinarith [abs_nonneg ω]
  have hb : |ω * (1 - δ)| ≤ 1 := by rw [abs_mul, abs_of_nonneg h1']; nlinarith [abs_nonneg ω]
  have c1 := Real.sin_bound ha
  have c2 := Real.sin_bound hb
  have q1 : |ω * δ| ^ 5 = |ω| ^ 5 * δ ^ 5 := by rw [abs_mul, abs_of_nonneg h0]; ring
  have q2 : |ω * (1 - δ)| ^ 5 = |ω| ^ 5 * (1 - δ) ^ 5 := by rw [abs_mul, abs_of_nonneg h1']; ring
  rw [q1] at c1; rw [q2] at c2
  have key : ((1 - δ) * Real.sin (ω * δ) - δ * Real.sin (ω * (1 - δ))) - δ * (1 - δ) * (1 - 2 * δ) * ω ^ 3 / 6
      = (1 - δ) * (Real.sin (ω * δ) - (ω * δ - (ω * δ) ^ 3 / 6)) + δ * (-(Real.sin (ω * (1 - δ)) - (ω * (1 - δ) - (ω * (1 - δ)) ^ 3 / 6))) := by
    ring
  rw [key]
  refine (abs_comb h0 h1).trans ?_
  rw [abs_neg]
  have hd : 0 ≤ δ * (1 - δ) := mul_nonneg h0 h1'
  have hw : 0 ≤ |ω| ^ 5 := by positivity
  calc (1 - δ) * |Real.sin (ω * δ) - (ω * δ - (ω * δ) ^ 3 / 6)| + δ * |Real.sin (ω * (1 - δ)) - (ω * (1 - δ) - (ω * (1 - δ)) ^ 3 / 6)|
      ≤ (1 - δ) * (|ω| ^ 5 * δ ^ 5 / 100) + δ * (|ω| ^ 5 * (1 - δ) ^ 5 / 100) := by gcongr
    _ = δ * (1 - δ) * |ω| ^ 5 / 100 * (δ ^ 4 + (1 - δ) ^ 4) := by ring
    _ ≤ δ * (1 - δ) * |ω| ^ 5 / 100 := by
        have : 0 ≤ δ * (1 - δ) * |ω| ^ 5 / 100 := by positivity
        have h4 : δ ^ 4 + (1 - δ) ^ 4 ≤ 1 := by nlinarith [mul_nonneg h0 h1', sq_nonneg δ, sq_nonneg (1 - δ), mul_nonneg (mul_nonneg h0 h1') (mul_nonneg h0 h1')]
        nlinarith


/-! ### OpenCV's cubic kernel (Keys, parameter A; OpenCV uses A = -3/4)
For a shift d ∈ [0,1] the four taps k = -1, 0, 1, 2 sit at distances 1+d, d, 1-d, 2-d, with
inner piece p(x) = (A+2)x³ - (A+3)x² + 1 and outer piece q(x) = A x³ - 5A x² + 8A x - 4A. -/

noncomputable def kp (A x : ℝ) : ℝ := (A + 2) * x ^ 3 - (A + 3) * x ^ 2 + 1
noncomputable def kq (A x : ℝ) : ℝ := A * x ^ 3 - 5 * A * x ^ 2 + 8 * A * x - 4 * A
noncomputable def wm1 (A d : ℝ) : ℝ := kq A (1 + d)
noncomputable def w0 (A d : ℝ) : ℝ := kp A d
noncomputable def w1 (A d : ℝ) : ℝ := kp A (1 - d)
noncomputable def w2 (A d : ℝ) : ℝ := kq A (2 - d)

theorem cubic_partition_of_unity (A d : ℝ) : wm1 A d + w0 A d + w1 A d + w2 A d = 1 := by
  unfold wm1 w0 w1 w2 kp kq; ring

/-- **Position bias of OpenCV's cubic transport (new, review E7):** the first moment of the taps is not d unless A = -1/2:
  Σ k w_k(d) - d = -(2A+1) d (1-d) (1-2d).  For A = -3/4, d = 3/8 this is 15/512 ≈ 0.0293 px per step, the measured drift. -/
theorem cubic_first_moment (A d : ℝ) :
    (-1) * wm1 A d + 0 * w0 A d + 1 * w1 A d + 2 * w2 A d - d = -(2 * A + 1) * d * (1 - d) * (1 - 2 * d) := by
  unfold wm1 w0 w1 w2 kp kq; ring

example : -(2 * (-3/4 : ℝ) + 1) * (3/8) * (1 - 3/8) * (1 - 2 * (3/8)) = 15 / 512 := by norm_num

theorem cubic_outer (A d : ℝ) : wm1 A d = A * d * (1 - d) ^ 2 ∧ w2 A d = A * d ^ 2 * (1 - d) := by
  unfold wm1 w2 kq; constructor <;> ring

theorem cubic_inner_nonneg {A x : ℝ} (hA : A ≤ 0) (h0 : 0 ≤ x) (h1 : x ≤ 1) : 0 ≤ kp A x := by
  have e : kp A x = (1 - x) * (1 + x - (A + 2) * x ^ 2) := by unfold kp; ring
  rw [e]
  apply mul_nonneg (by linarith)
  nlinarith [mul_nonneg h0 (by linarith : (0:ℝ) ≤ 1 - x), sq_nonneg x]

/-- Sum of absolute weights: 1 - 2A d(1-d) for A ≤ 0 (inner weights ≥ 0, outer ≤ 0). -/
theorem cubic_abs_sum {A d : ℝ} (hA : A ≤ 0) (h0 : 0 ≤ d) (h1 : d ≤ 1) :
    |wm1 A d| + |w0 A d| + |w1 A d| + |w2 A d| = 1 - 2 * A * d * (1 - d) := by
  obtain ⟨o1, o2⟩ := cubic_outer A d
  have n1 : wm1 A d ≤ 0 := by rw [o1]; exact mul_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonpos_of_nonneg hA h0) (sq_nonneg _) |>.trans (le_refl _)
  have n2 : w2 A d ≤ 0 := by rw [o2]; exact mul_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonpos_of_nonneg hA (sq_nonneg _)) (by linarith)
  have p0 : 0 ≤ w0 A d := cubic_inner_nonneg hA h0 h1
  have p1 : 0 ≤ w1 A d := cubic_inner_nonneg hA (by linarith) (by linarith)
  rw [abs_of_nonpos n1, abs_of_nonneg p0, abs_of_nonneg p1, abs_of_nonpos n2]
  have := cubic_partition_of_unity A d
  rw [o1, o2] at this ⊢
  nlinarith

/-- ℓ∞ gain of one cubic remap per axis: at most 1 - A/2 (= 11/8 for A = -3/4), attained at d = 1/2. -/
theorem cubic_abs_sum_le {A d : ℝ} (hA : A ≤ 0) (h0 : 0 ≤ d) (h1 : d ≤ 1) :
    |wm1 A d| + |w0 A d| + |w1 A d| + |w2 A d| ≤ 1 - A / 2 := by
  rw [cubic_abs_sum hA h0 h1]
  nlinarith [sq_nonneg (d - 1/2)]

example : (1 - (-3/4 : ℝ) / 2) ^ 2 = 121 / 64 := by norm_num

/-- A weighted sum is bounded by (Σ|w|)·max|x| (used for the ℓ∞ operator bounds; for a separable 2-D kernel the
absolute sums multiply, `Finset.sum_mul_sum`). -/
theorem abs_weighted_sum_le {ι : Type*} (S : Finset ι) (w x : ι → ℝ) {M : ℝ} (hx : ∀ i ∈ S, |x i| ≤ M) :
    |∑ i ∈ S, w i * x i| ≤ (∑ i ∈ S, |w i|) * M := by
  calc |∑ i ∈ S, w i * x i| ≤ ∑ i ∈ S, |w i * x i| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ i ∈ S, |w i| * M := by
        apply Finset.sum_le_sum; intro i hi; rw [abs_mul]
        exact mul_le_mul_of_nonneg_left (hx i hi) (abs_nonneg _)
    _ = (∑ i ∈ S, |w i|) * M := by rw [Finset.sum_mul]

/-- **Cubic amplifies (E1):** at d = 1/2 the relative response is real, 2(w₀ cos(ω/2) + w₋₁ cos(3ω/2)); for A = -3/4 and
period 8 (ω = π/4) it exceeds 1 (numerically 1.0254). -/
theorem cubic_half_weights : w0 (-3/4) (1/2) = 19 / 32 ∧ wm1 (-3/4) (1/2) = -3 / 32 := by
  unfold w0 wm1 kp kq; constructor <;> norm_num

theorem cubic_amplifies_period8 :
    1 < 2 * (19 / 32 * Real.cos (Real.pi / 8) + (-3 / 32) * Real.cos (3 * Real.pi / 8)) := by
  have c3 : Real.cos (3 * Real.pi / 8) = Real.sin (Real.pi / 8) := by
    rw [← Real.cos_pi_div_two_sub]; congr 1; ring
  rw [c3, Real.cos_pi_div_eight, Real.sin_pi_div_eight]
  have s2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  have s2l : 1.4142 ≤ Real.sqrt 2 := by
    rw [show (1.4142:ℝ) = Real.sqrt (1.4142 ^ 2) by rw [Real.sqrt_sq (by norm_num)]]
    exact Real.sqrt_le_sqrt (by norm_num)
  have s2u : Real.sqrt 2 ≤ 1.4143 := by
    rw [show (1.4143:ℝ) = Real.sqrt (1.4143 ^ 2) by rw [Real.sqrt_sq (by norm_num)]]
    exact Real.sqrt_le_sqrt (by norm_num)
  have ap : 1.847 ≤ Real.sqrt (2 + Real.sqrt 2) := by
    rw [show (1.847:ℝ) = Real.sqrt (1.847 ^ 2) by rw [Real.sqrt_sq (by norm_num)]]
    exact Real.sqrt_le_sqrt (by nlinarith)
  have am : Real.sqrt (2 - Real.sqrt 2) ≤ 0.766 := by
    rw [show (0.766:ℝ) = Real.sqrt (0.766 ^ 2) by rw [Real.sqrt_sq (by norm_num)]]
    exact Real.sqrt_le_sqrt (by nlinarith)
  nlinarith

end TexFlux
