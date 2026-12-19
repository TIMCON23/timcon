import DualControlModel.ArticleFormulas

/-!
# Пояснення формул статті про подвійний контроль із фрактальною корекцією

Цей файл є навігаційним описом формул PDF v4. Основні числові означення та
доведення рівнянь (7)--(15) містяться в `DualControlModel.ArticleFormulas`.
Рівняння (1)--(6) включають опис часового ряду, вікна, статистик і DFA;
обчислення DFA та МНК-оцінки Херста є алгоритмами над вибірками, тому їхня
реалізація міститься у Python-модулі `app/ml/dual_control.py`.

## Позначення й зміст рівнянь

1. **Часовий ряд:** `X = {x₁, ..., xₜ, ..., xₙ}`, кожне спостереження є дійсним.
2. **Нормування:** `x̃ₜ = (xₜ - x_min) / (x_max - x_min + ε)`, де мінімум і
   максимум беруться з нормального еталонного інтервалу. Реалізація додає
   додатне `ε`, щоб знаменник залишався додатним і на сталому еталоні.
3. **Ковзне вікно:** останні `n` значень до моменту `t`; на початку потоку
   використовують доступний префікс після накопичення щонайменше двох точок.
4. **Локальні статистики:** середнє `μₜ` та вибіркове СКВ `σₜ` із дільником
   `n - 1`, визначені для `n ≥ 2`.
5. **DFA:** з відхилень від середнього будують інтегрований профіль `Y(k)`,
   у сегментах масштабу `s` віднімають лінійний МНК-тренд і рахують RMS
   флуктуацію. Доступні напрямки `forward` і `bidirectional`; двонапрямний
   варіант враховує хвостові точки, що не утворили повного сегмента.
6. **Показник Херста:** це МНК-нахил `log F(s)` від `log s`, обрізаний до
   `[0.1, 0.9]`. Формула похідної в тексті статті для дискретних масштабів
   реалізується як регресійний нахил.
7. **Напівширина порога:** `Bₜ(n) = k(Hₜ) * σ₀ * n^(Hₜ - 0.5)`.
8. **Адаптивний множник:** `k(H) = k_base / (1 + α * |H - 0.5|)`;
   за `k_base > 0`, `α ≥ 0` знаменник додатний.
9--10. **Межі:** `T_upper = μ_eff + B`, `T_lower = μ_eff - B`; `μ_eff`
   береться з еталонного стану, якщо буфер заморожений.
11. **Замороження і відновлення:** тривога фіксує `(μ_ref, H_ref)`. Буфер
   розморожується після завершення підтвердженої тривоги, спадання CUSUM до
   `ε_S` або нижче та `K_rec` послідовних штатних відліків.
12. **Перший рівень:** вихід за межі еквівалентний `|xₜ - μ_eff| > B`, якщо
   `B ≥ 0`.
13. **CUSUM:** `S₀ = 0`, `Sₜ = max(0, Sₜ₋₁ + |xₜ - μ_eff| - B)`;
   статистичний сигнал виникає при `Sₜ > γ σ₀`.
14. **Фрактальний рівень:** сигнал виникає при перевищенні порога відхилення
   Hurst від еталона, міжмасштабної різниці або залишку DFA scaling.
15. **Підтвердження:** `(A_stat AND F) OR (ΔH_multi > θ_crit)`, де
   `θ_crit > θ_multi`.

Формалізовані означення рівнянь (7)--(15) імпортовано з
`DualControlModel.ArticleFormulas`; цей модуль додає пояснення позначень і
областей застосування. Lean доводить властивості формальних означень, а
числові алгоритми вибіркової статистики та DFA тестуються в Python.
-/

namespace DualControlModel.ArticleGuide

/-! Нормування зі специфікації. `epsilon > 0` гарантує ненульовий
   знаменник, зокрема коли еталонний діапазон вироджений. -/
noncomputable def normalize (x xMin xMax epsilon : ℝ) : ℝ :=
  (x - xMin) / (xMax - xMin + epsilon)

theorem normalization_denominator_pos (xMin xMax epsilon : ℝ)
    (hEpsilon : 0 < epsilon) (hRange : xMin ≤ xMax) :
    0 < xMax - xMin + epsilon := by
  linarith

/-! Hurst clipping function from equation (6). -/
noncomputable def clipHurst (h : ℝ) : ℝ := max (1 / 10) (min (9 / 10) h)

theorem clipped_hurst_lower_bound (h : ℝ) : 1 / 10 ≤ clipHurst h := by
  unfold clipHurst
  exact le_max_left _ _

theorem clipped_hurst_upper_bound (h : ℝ) : clipHurst h ≤ 9 / 10 := by
  unfold clipHurst
  exact max_le (by norm_num) (min_le_left _ _)

/-! A Boolean representation of the indicator function I(condition). -/
def indicator (condition : Prop) [Decidable condition] : ℕ :=
  if condition then 1 else 0

theorem indicator_is_one (condition : Prop) [Decidable condition]
    (h : condition) : indicator condition = 1 := by
  simp [indicator, h]

theorem indicator_is_zero (condition : Prop) [Decidable condition]
    (h : ¬ condition) : indicator condition = 0 := by
  simp [indicator, h]

end DualControlModel.ArticleGuide
