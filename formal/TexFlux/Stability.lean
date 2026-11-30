/-
TexFlux — stability (Prop. 6 of an earlier draft; not numbered in the current paper), split as the review asked into three different properties:
  (i)   range boundedness: a discrete maximum principle for any flow (bilinear or limited transports, fusion weights in [0,1]);
  (ii)  norm bound for general transports/corrections (BIBO with ρ = γ a w);
  (iii) error contraction between two trajectories, which needs the Lipschitz constant L and holds when aL < 1
        (limited BFECC: L ≤ 2 in ℓ∞, so only a < 1/2) — boundedness (i) is NOT non-expansiveness.
-/
import Mathlib

namespace TexFlux

/-- A convex combination of values in [m, M] stays in [m, M] (bilinear remap, and the fusion step). -/
theorem convex_mem {m M x y w : ℝ} (hw0 : 0 ≤ w) (hw1 : w ≤ 1) (hx : x ∈ Set.Icc m M) (hy : y ∈ Set.Icc m M) :
    (1 - w) * x + w * y ∈ Set.Icc m M := by
  obtain ⟨hx0, hx1⟩ := hx; obtain ⟨hy0, hy1⟩ := hy
  constructor <;> nlinarith

/-- Any interpolation with non-negative weights summing to one maps [m, M]-valued data into [m, M]. -/
theorem weighted_mem {ι : Type*} (S : Finset ι) (w x : ι → ℝ) {m M : ℝ} (hw : ∀ i ∈ S, 0 ≤ w i) (hs : ∑ i ∈ S, w i = 1)
    (hx : ∀ i ∈ S, x i ∈ Set.Icc m M) : ∑ i ∈ S, w i * x i ∈ Set.Icc m M := by
  constructor
  · calc m = ∑ i ∈ S, w i * m := by rw [← Finset.sum_mul, hs, one_mul]
      _ ≤ ∑ i ∈ S, w i * x i := Finset.sum_le_sum fun i hi => mul_le_mul_of_nonneg_left (hx i hi).1 (hw i hi)
  · calc ∑ i ∈ S, w i * x i ≤ ∑ i ∈ S, w i * M := Finset.sum_le_sum fun i hi => mul_le_mul_of_nonneg_left (hx i hi).2 (hw i hi)
      _ = M := by rw [← Finset.sum_mul, hs, one_mul]

/-- The min–max limiter: clamping to [lo, hi] with m ≤ lo and hi ≤ M lands in [m, M], whatever the unclamped value. -/
theorem clamp_mem {m M o lo hi : ℝ} (hlo : m ≤ lo) (hlh : lo ≤ hi) (hhi : hi ≤ M) :
    min (max o lo) hi ∈ Set.Icc m M := by
  constructor
  · exact le_min (le_trans hlo (le_max_right _ _)) (le_trans hlo hlh)
  · exact le_trans (min_le_right _ _) hhi

/-- **Discrete maximum principle (stability (i)).** Let every transport output stay in the range of its input
(`hT`, true for bilinear remap and for any limited transport), every fusion weight lie in [0,1], and inputs and the initial
state lie in [m, M]. Then every state lies in [m, M], for any flow and any a ≤ 1 (no a < 1 needed). -/
theorem max_principle {P : Type*} (T : ℕ → (P → ℝ) → (P → ℝ)) (w : ℕ → P → ℝ) (x s : ℕ → P → ℝ) {m M : ℝ}
    (hT : ∀ t (u : P → ℝ), (∀ q, u q ∈ Set.Icc m M) → ∀ p, T t u p ∈ Set.Icc m M)
    (hw : ∀ t p, 0 ≤ w t p ∧ w t p ≤ 1) (hx : ∀ t p, x t p ∈ Set.Icc m M) (h0 : ∀ p, s 0 p ∈ Set.Icc m M)
    (hs : ∀ t p, s (t + 1) p = (1 - w t p) * x (t + 1) p + w t p * T t (s t) p) :
    ∀ t p, s t p ∈ Set.Icc m M := by
  intro t
  induction t with
  | zero => exact h0
  | succ n ih =>
    intro p
    rw [hs]
    exact convex_mem (hw n p).1 (hw n p).2 (hx (n + 1) p) (hT n (s n) ih p)

/-- **Norm recursion (stability (ii)).** If e_{t+1} ≤ ρ e_t + γ b_{t+1} with ρ ≥ 0, then
e_t ≤ ρ^t e_0 + γ Σ_{k<t} ρ^{t-1-k} b_{k+1}. (Used with e = ‖s_t‖, ρ = γ a w; and with e = ‖s_t - s'_t‖, ρ = aL for (iii).) -/
theorem norm_recursion (e b : ℕ → ℝ) {ρ γ : ℝ} (hρ : 0 ≤ ρ) (h : ∀ t, e (t + 1) ≤ ρ * e t + γ * b (t + 1)) (t : ℕ) :
    e t ≤ ρ ^ t * e 0 + γ * ∑ k ∈ Finset.range t, ρ ^ (t - 1 - k) * b (k + 1) := by
  induction t with
  | zero => simp
  | succ n ih =>
    calc e (n + 1) ≤ ρ * e n + γ * b (n + 1) := h n
      _ ≤ ρ * (ρ ^ n * e 0 + γ * ∑ k ∈ Finset.range n, ρ ^ (n - 1 - k) * b (k + 1)) + γ * b (n + 1) := by gcongr
      _ = ρ ^ (n + 1) * e 0 + γ * ∑ k ∈ Finset.range (n + 1), ρ ^ (n + 1 - 1 - k) * b (k + 1) := by
        simp only [Finset.sum_range_succ, Nat.add_sub_cancel, Nat.sub_self, pow_zero, one_mul]
        have hs : ρ * ∑ k ∈ Finset.range n, ρ ^ (n - 1 - k) * b (k + 1) = ∑ k ∈ Finset.range n, ρ ^ (n - k) * b (k + 1) := by
          rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun k hk => ?_
          have hk' : k < n := Finset.mem_range.mp hk
          rw [show n - k = (n - 1 - k) + 1 by omega, pow_succ]; ring
        rw [pow_succ]; linear_combination γ * hs

/-- Consequence: if ρ < 1 and |b| ≤ B, the bound stays below e_0 + γB/(1-ρ) for all t (uniform boundedness). -/
theorem geometric_bound {ρ γ B : ℝ} (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) (hγ : 0 ≤ γ) (hB : 0 ≤ B) (t : ℕ) :
    γ * ∑ k ∈ Finset.range t, ρ ^ (t - 1 - k) * B ≤ γ * B / (1 - ρ) := by
  have e : ∑ k ∈ Finset.range t, ρ ^ (t - 1 - k) * B = B * ∑ k ∈ Finset.range t, ρ ^ k := by
    rw [← Finset.sum_range_reflect, Finset.mul_sum]
    refine Finset.sum_congr rfl fun k hk => ?_
    have hk' := Finset.mem_range.mp hk
    rw [show t - 1 - (t - 1 - k) = k by omega]; ring
  rw [e, mul_div_assoc, ← mul_assoc]
  have hs : ∑ k ∈ Finset.range t, ρ ^ k ≤ 1 / (1 - ρ) := by
    rw [geom_sum_eq (by linarith)]
    have e2 : (ρ ^ t - 1) / (ρ - 1) = (1 - ρ ^ t) / (1 - ρ) := by
      rw [← neg_div_neg_eq]; congr 1 <;> ring
    rw [e2]
    exact div_le_div_of_nonneg_right (by linarith [pow_nonneg hρ0 t]) (by linarith)
  calc γ * B * ∑ k ∈ Finset.range t, ρ ^ k ≤ γ * B * (1 / (1 - ρ)) := by
        exact mul_le_mul_of_nonneg_left hs (mul_nonneg hγ hB)
    _ = γ * (B / (1 - ρ)) := by ring

/-- Energy correction, pointwise: with |y|, |blur y| ≤ Y and 1 ≤ g ≤ c, |y + (g-1)(y - blur y)| ≤ (2c - 1) Y. -/
theorem energy_correction_bound {y b g c Y : ℝ} (hy : |y| ≤ Y) (hb : |b| ≤ Y) (hg1 : 1 ≤ g) (hgc : g ≤ c) :
    |y + (g - 1) * (y - b)| ≤ (2 * c - 1) * Y := by
  have hY : 0 ≤ Y := le_trans (abs_nonneg _) hy
  calc |y + (g - 1) * (y - b)| ≤ |y| + |g - 1| * (|y| + |b|) := by
        calc |y + (g - 1) * (y - b)| ≤ |y| + |(g - 1) * (y - b)| := abs_add_le _ _
          _ = |y| + |g - 1| * |y - b| := by rw [abs_mul]
          _ ≤ |y| + |g - 1| * (|y| + |b|) := by gcongr; exact abs_sub _ _
    _ ≤ Y + (c - 1) * (Y + Y) := by
        rw [abs_of_nonneg (by linarith : 0 ≤ g - 1)]
        gcongr; linarith
    _ = (2 * c - 1) * Y := by ring

/-- The limiter is 1-Lipschitz in each argument (ℓ∞): this is why limited BFECC has Lipschitz constant
max(‖linear part‖, 1) = 2 for bilinear remaps. -/
theorem clamp_lipschitz (o lo hi o' lo' hi' : ℝ) :
    |min (max o lo) hi - min (max o' lo') hi'| ≤ max (max |o - o'| |lo - lo'|) |hi - hi'| := by
  calc |min (max o lo) hi - min (max o' lo') hi'| ≤ max |max o lo - max o' lo'| |hi - hi'| := abs_min_sub_min_le_max _ _ _ _
    _ ≤ max (max |o - o'| |lo - lo'|) |hi - hi'| := max_le_max (abs_max_sub_max_le_max _ _ _ _) le_rfl

/-- ℓ∞ norm of the linear BFECC operator W(I + (I - W'W)/2): by the triangle inequality it is at most
w(1 + (1 + w'w)/2) for ‖W‖ ≤ w, ‖W'‖ ≤ w'; for bilinear remaps (w = w' = 1) this is 2. -/
theorem bfecc_linear_bound {w w' S : ℝ} (hw : 0 ≤ w) (_hS : 0 ≤ S) {X : ℝ} (hX : X ≤ S + (S + w' * w * S) / 2) :
    w * X ≤ w * (1 + (1 + w' * w) / 2) * S := by
  have : w * X ≤ w * (S + (S + w' * w * S) / 2) := mul_le_mul_of_nonneg_left hX hw
  linarith [this]

example : (1 : ℝ) * (1 + (1 + 1 * 1) / 2) = 2 := by norm_num

/-- Thresholds quoted in the paper: plain cubic (w = 121/64 per frame in ℓ∞) is covered only for a < 64/121 ≈ 0.529;
energy correction with c = 1.3 (γ = 1.6) only for a < 0.625; limited BFECC error contraction (L = 2) only for a < 1/2. -/
theorem thresholds : (64 / 121 : ℝ) * (121 / 64) = 1 ∧ (0.625 : ℝ) * 1.6 = 1 ∧ (2 * 1.3 - 1 : ℝ) = 1.6 ∧ (1 / 2 : ℝ) * 2 = 1 := by
  norm_num

end TexFlux
