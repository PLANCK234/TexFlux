/-
TexFlux — Proposition 4 (DGAF-VSR's OGWM as a transport), 1-D, from the operator definition.

OGWM (Xu et al., CVPR 2026): nearest ×4 up-sampling, bilinear warp on the ×4 grid, nearest ×1/4 down-sampling.
Target pixel n, content displaced by r ∈ [0,1): sample x at n - r. On the ×4 grid this is position 4(n - r) + c, where c is the
sub-pixel of each block kept by the down-sampling: c = 3/2 (block centre; zero flow = identity) or c = 0 (torch's nearest
down-sampling keeps the top-left sub-pixel, the released code's convention).
Result: a two-tap interpolator (1-λ) x_n + λ x_{n-1} with λ = clip(4r - 3/2, 0, 1) (centred) or λ = min(1, 4r) (torch),
instead of λ = r (bilinear).
-/
import Mathlib

namespace TexFlux

/-- nearest ×4 up-sampling: sub-pixel m belongs to block ⌊m/4⌋ (Int `/` is floor division for a positive divisor). -/
def upNearest (x : ℤ → ℝ) (m : ℤ) : ℝ := x (m / 4)

/-- bilinear sample of a sequence at a real position. -/
noncomputable def sampleLin (u : ℤ → ℝ) (q : ℝ) : ℝ :=
  (1 - (q - ⌊q⌋)) * u ⌊q⌋ + (q - ⌊q⌋) * u (⌊q⌋ + 1)

noncomputable def ogwm (c : ℝ) (x : ℤ → ℝ) (r : ℝ) (n : ℤ) : ℝ := sampleLin (upNearest x) (4 * ((n : ℝ) - r) + c)

noncomputable def lamC (r : ℝ) : ℝ := max 0 (min 1 (4 * r - 3 / 2))
noncomputable def lamT (r : ℝ) : ℝ := min 1 (4 * r)

lemma up_block (x : ℤ → ℝ) {m n : ℤ} (h0 : 4 * n ≤ m) (h1 : m ≤ 4 * n + 3) : upNearest x m = x n := by
  unfold upNearest; congr 1; omega

/-- **Prop. 4 (centred down-sampling).** -/
theorem ogwm_centred (x : ℤ → ℝ) {r : ℝ} (h0 : 0 ≤ r) (h1 : r < 1) (n : ℤ) :
    ogwm (3 / 2) x r n = (1 - lamC r) * x n + lamC r * x (n - 1) := by
  unfold ogwm sampleLin
  set q : ℝ := 4 * ((n : ℝ) - r) + 3 / 2 with hq
  rcases le_or_gt r (3 / 8) with hA | hA
  · -- q ∈ [4n, 4n + 3/2]: both taps in block n
    have lo : 4 * n ≤ ⌊q⌋ := Int.le_floor.mpr (by push_cast; linarith)
    have hi : ⌊q⌋ < 4 * n + 2 := Int.floor_lt.mpr (by push_cast; linarith)
    rw [up_block x lo (by omega), up_block x (by omega : 4 * n ≤ ⌊q⌋ + 1) (by omega)]
    have : lamC r = 0 := by unfold lamC; rw [max_eq_left]; exact min_le_of_right_le (by linarith)
    rw [this]; ring
  rcases lt_or_ge r (5 / 8) with hB | hB
  · -- q ∈ (4n - 1, 4n): ⌊q⌋ = 4n - 1
    have fl : ⌊q⌋ = 4 * n - 1 := by
      rw [Int.floor_eq_iff]; push_cast; constructor <;> linarith
    rw [fl, up_block x (n := n - 1) (by omega) (by omega), show 4 * n - 1 + 1 = 4 * n by ring,
      up_block x (n := n) (by omega) (by omega)]
    have : lamC r = 4 * r - 3 / 2 := by
      unfold lamC; rw [min_eq_right (by linarith), max_eq_right (by linarith)]
    rw [this, hq]; push_cast; ring
  · -- q ∈ (4n - 5/2, 4n - 1]: both taps in block n - 1 (or the second has weight 0)
    have hl : lamC r = 1 := by unfold lamC; rw [min_eq_left (by linarith), max_eq_right (by norm_num)]
    rw [hl]
    have lo : 4 * (n - 1) ≤ ⌊q⌋ := Int.le_floor.mpr (by push_cast; linarith)
    have hi : ⌊q⌋ ≤ 4 * n - 1 := by
      have : ⌊q⌋ < 4 * n := Int.floor_lt.mpr (by push_cast; linarith)
      omega
    rw [up_block x (n := n - 1) lo (by omega)]
    rcases lt_or_eq_of_le hi with hlt | heq
    · rw [up_block x (n := n - 1) (by omega) (by omega)]; ring
    · have hq0 : q - ⌊q⌋ = 0 := by
        have : q ≤ 4 * n - 1 := by rw [hq]; linarith
        have : (⌊q⌋ : ℝ) ≤ q := Int.floor_le q
        rw [heq] at this ⊢; push_cast at this ⊢; linarith
      rw [hq0]; ring

/-- **Prop. 4 (torch's top-left down-sampling, the released code).** -/
theorem ogwm_torch (x : ℤ → ℝ) {r : ℝ} (h0 : 0 ≤ r) (h1 : r < 1) (n : ℤ) :
    ogwm 0 x r n = (1 - lamT r) * x n + lamT r * x (n - 1) := by
  unfold ogwm sampleLin
  set q : ℝ := 4 * ((n : ℝ) - r) + 0 with hq
  rcases eq_or_lt_of_le h0 with hz | hpos
  · subst hz
    have fl : ⌊q⌋ = 4 * n := by rw [hq, Int.floor_eq_iff]; push_cast; constructor <;> linarith
    have : lamT 0 = 0 := by unfold lamT; norm_num
    rw [fl, this, up_block x (n := n) (by omega) (by omega)]
    have : q - ((4 * n : ℤ) : ℝ) = 0 := by rw [hq]; push_cast; ring
    rw [this]; ring
  rcases le_or_gt r (1 / 4) with hA | hA
  · have fl : ⌊q⌋ = 4 * n - 1 := by rw [Int.floor_eq_iff]; push_cast; constructor <;> linarith
    rw [fl, up_block x (n := n - 1) (by omega) (by omega), show 4 * n - 1 + 1 = 4 * n by ring,
      up_block x (n := n) (by omega) (by omega)]
    have : lamT r = 4 * r := by unfold lamT; rw [min_eq_right (by linarith)]
    rw [this]; push_cast; ring
  · have hl : lamT r = 1 := by unfold lamT; rw [min_eq_left (by linarith)]
    rw [hl]
    have lo : 4 * (n - 1) ≤ ⌊q⌋ := Int.le_floor.mpr (by push_cast; linarith)
    have hi : ⌊q⌋ < 4 * n - 1 := Int.floor_lt.mpr (by push_cast; linarith)
    rw [up_block x (n := n - 1) lo (by omega), up_block x (n := n - 1) (by omega) (by omega)]; ring

/-- Centred OGWM never dissipates more than bilinear: λ(1-λ) ≤ r(1-r) on [0,1]. -/
theorem lamC_dissipation_le {r : ℝ} (h0 : 0 ≤ r) (h1 : r ≤ 1) : lamC r * (1 - lamC r) ≤ r * (1 - r) := by
  unfold lamC
  rcases le_total (4 * r - 3 / 2) 0 with h | h
  · rw [min_eq_right (by linarith), max_eq_left h]; nlinarith
  rcases le_total (4 * r - 3 / 2) 1 with h' | h'
  · rw [min_eq_right h', max_eq_right h]; nlinarith [sq_nonneg (r - 1 / 2)]
  · rw [min_eq_left h', max_eq_right (by norm_num)]; nlinarith

/-- The torch convention can dissipate MORE than bilinear (review item 2.4): r = 1/8 gives λ = 1/2. -/
theorem lamT_counterexample : lamT (1 / 8) * (1 - lamT (1 / 8)) > (1 / 8) * (1 - 1 / 8) := by
  unfold lamT; norm_num

/-- Position error of centred OGWM: |λ(r) - r| ≤ 3/8. -/
theorem lamC_position_error {r : ℝ} (h0 : 0 ≤ r) (h1 : r ≤ 1) : |lamC r - r| ≤ 3 / 8 := by
  unfold lamC; rw [abs_le]
  rcases le_total (4 * r - 3 / 2) 0 with h | h
  · rw [min_eq_right (by linarith), max_eq_left h]; constructor <;> linarith
  rcases le_total (4 * r - 3 / 2) 1 with h' | h'
  · rw [min_eq_right h', max_eq_right h]; constructor <;> linarith
  · rw [min_eq_left h', max_eq_right (by norm_num)]; constructor <;> linarith

end TexFlux
