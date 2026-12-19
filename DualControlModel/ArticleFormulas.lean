import Mathlib

/-!
Formalization of the principal equations (7)--(15) in the supplied PDF.

The PDF gives (7) B(n) = k(H) * sigma₀ * n^(H - 0.5), (8) k(H) =
k_base / (1 + alpha * |H - 0.5|), (9)--(10) the two limits, (11) baseline
freezing, (12) the amplitude test, (13) CUSUM, (14) the three fractal tests,
and (15) the confirmed alarm rule.

The earlier DOCX text extraction did not expose the equation objects. The PDF
does contain equations (7) and (8); they are included here.
-/

namespace DualControlModel.Article

noncomputable def kAdapt (kBase α H : ℝ) : ℝ :=
  kBase / (1 + α * |H - 1 / 2|)

noncomputable def halfWidth (kBase α σ₀ H : ℝ) (n : ℕ) : ℝ :=
  kAdapt kBase α H * σ₀ * (n : ℝ) ^ (H - 1 / 2)

def upperLimit (μ B : ℝ) : ℝ := μ + B
def lowerLimit (μ B : ℝ) : ℝ := μ - B

theorem adaptive_denominator_pos (α H : ℝ) (hα : 0 ≤ α) :
    0 < 1 + α * |H - 1 / 2| := by
  have habs : 0 ≤ |H - 1 / 2| := abs_nonneg _
  nlinarith [mul_nonneg hα habs]

theorem halfWidth_pos (kBase α σ₀ H : ℝ) (n : ℕ)
    (hk : 0 < kBase) (hα : 0 ≤ α) (hσ : 0 < σ₀) (hn : 0 < n) :
    0 < halfWidth kBase α σ₀ H n := by
  unfold halfWidth kAdapt
  have hden : 0 < 1 + α * |H - 1 / 2| := adaptive_denominator_pos α H hα
  have hk' : 0 < kBase / (1 + α * |H - 1 / 2|) := div_pos hk hden
  have hn' : 0 < (n : ℝ) := Nat.cast_pos.mpr hn
  have hp : 0 < (n : ℝ) ^ (H - 1 / 2) := Real.rpow_pos_of_pos hn' _
  exact mul_pos (mul_pos hk' hσ) hp

theorem outside_limits_iff_abs_error (x μ B : ℝ) (hB : 0 ≤ B) :
    (x > upperLimit μ B ∨ x < lowerLimit μ B) ↔ |x - μ| > B := by
  unfold upperLimit lowerLimit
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

def cusumStep (sPrev x μ B : ℝ) : ℝ := max 0 (sPrev + |x - μ| - B)
def cusumThreshold (γ σ₀ : ℝ) : ℝ := γ * σ₀

theorem cusumStep_nonneg (sPrev x μ B : ℝ) : 0 ≤ cusumStep sPrev x μ B := by
  unfold cusumStep
  exact le_max_left 0 _

def amplitudeWarning (x μ B : ℝ) : Prop := |x - μ| > B

noncomputable def hurstDeviation (H HRef : ℝ) : ℝ := |H - HRef|
noncomputable def multiscaleDeviation (HShort HLong : ℝ) : ℝ := |HShort - HLong|
noncomputable def dfaScalingResidual (fluctuation H n c₀ : ℝ) : ℝ :=
  |Real.log fluctuation - H * Real.log n - c₀|

def fractalWarning (hurstDev θRef multiDev θMulti scaleResidual δF : ℝ) : Prop :=
  hurstDev > θRef ∨ multiDev > θMulti ∨ scaleResidual > δF

theorem hurstDeviation_nonneg (H HRef : ℝ) : 0 ≤ hurstDeviation H HRef := abs_nonneg _
theorem multiscaleDeviation_nonneg (HShort HLong : ℝ) :
    0 ≤ multiscaleDeviation HShort HLong := abs_nonneg _
theorem dfaScalingResidual_nonneg (fluctuation H n c₀ : ℝ) :
    0 ≤ dfaScalingResidual fluctuation H n c₀ := abs_nonneg _

/- Equation (11): select the current estimate during normal adaptation and
   retain the reference estimate when the preceding level-1 indicator is set. -/
def baselineUpdate (freeze : Bool) (reference candidate : ℝ) : ℝ :=
  if freeze then reference else candidate

theorem frozen_baseline_unchanged (reference candidate : ℝ) :
    baselineUpdate true reference candidate = reference := by
  simp [baselineUpdate]

def confirmedAlarm (statAlarm fractalAlarm criticalMultiScale : Prop) : Prop :=
  (statAlarm ∧ fractalAlarm) ∨ criticalMultiScale

theorem no_confirmed_alarm_without_any_trigger
    (statAlarm fractalAlarm criticalMultiScale : Prop)
    (hStat : ¬ statAlarm) (hCritical : ¬ criticalMultiScale) :
    ¬ confirmedAlarm statAlarm fractalAlarm criticalMultiScale := by
  unfold confirmedAlarm
  rintro (⟨hS, _⟩ | hC)
  · exact hStat hS
  · exact hCritical hC

theorem article_window_sizes_ordered : (30 : ℕ) < 120 := by norm_num
theorem article_cusum_gamma_positive : (0 : ℝ) < 3 := by norm_num

end DualControlModel.Article
