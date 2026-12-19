import Mathlib

namespace DualControlModel

/-! Core algebraic facts for the fractal threshold and two-level decision rule. -/

noncomputable def k_adapt (k_base α H : ℝ) : ℝ :=
  k_base / (1 + α * |H - 1 / 2|)

noncomputable def B_halfwidth (k_base α H σ₀ n : ℝ) : ℝ :=
  k_adapt k_base α H * σ₀ * n ^ (H - 1 / 2)

theorem denom_pos (α H : ℝ) (hα : 0 ≤ α) :
    0 < 1 + α * |H - 1 / 2| := by
  have habs : 0 ≤ |H - 1 / 2| := abs_nonneg _
  nlinarith [mul_nonneg hα habs]

theorem threshold_strictly_pos (k_base α H σ₀ n : ℝ)
    (hk : 0 < k_base) (hα : 0 ≤ α) (hσ : 0 < σ₀) (hn : 0 < n) :
    0 < B_halfwidth k_base α H σ₀ n := by
  unfold B_halfwidth k_adapt
  have h_denom : 0 < 1 + α * |H - 1 / 2| := denom_pos α H hα
  have h_k : 0 < k_base / (1 + α * |H - 1 / 2|) := div_pos hk h_denom
  have h_pow : 0 < n ^ (H - 1 / 2) := Real.rpow_pos_of_pos hn _
  exact mul_pos (mul_pos h_k hσ) h_pow

def T_upper (μ B : ℝ) : ℝ := μ + B
def T_lower (μ B : ℝ) : ℝ := μ - B

theorem level1_equivalence (x μ B : ℝ) (hB : 0 ≤ B) :
    (x > T_upper μ B ∨ x < T_lower μ B) ↔ |x - μ| > B := by
  unfold T_upper T_lower
  constructor
  · rintro (h | h)
    · have hpos : 0 < x - μ := by linarith
      rw [abs_of_pos hpos]
      linarith
    · have hneg : x - μ < 0 := by linarith
      rw [abs_of_neg hneg]
      linarith
  · intro h
    by_cases hpos : 0 ≤ x - μ
    · rw [abs_of_nonneg hpos] at h
      left
      linarith
    · have hneg : x - μ < 0 := lt_of_not_ge hpos
      rw [abs_of_neg hneg] at h
      right
      linarith

def cusum_step (S_prev x μ B : ℝ) : ℝ :=
  max 0 (S_prev + |x - μ| - B)

theorem cusum_nonneg (S_prev x μ B : ℝ) : 0 ≤ cusum_step S_prev x μ B := by
  unfold cusum_step
  exact le_max_left 0 _

def decision_rule (A_stat F_t crit_H : Prop) : Prop :=
  (A_stat ∧ F_t) ∨ crit_H

theorem false_alarm_suppression (A_stat F_t crit_H : Prop)
    (h_no_frac : ¬ F_t) (h_no_crit : ¬ crit_H) :
    ¬ decision_rule A_stat F_t crit_H := by
  unfold decision_rule
  rintro (h_conj | h_crit)
  · exact h_no_frac h_conj.2
  · exact h_no_crit h_crit

end DualControlModel
