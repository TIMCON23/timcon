import unittest

import numpy as np

from app.ml.dual_control import (
    DualControlConfig,
    DualControlState,
    dfa_fluctuation,
    estimate_hurst_ols,
    is_confirmed_alarm,
    normalize_against_baseline,
    step_dual_control,
)


class DualControlFormulaTests(unittest.TestCase):
    """Перевірки формул і потокової логіки методу подвійного контролю."""

    def test_degenerate_baseline_normalization_does_not_divide_by_zero(self):
        """Перевіряє, що нормування з постійним еталоном лишається скінченним."""
        normalized = normalize_against_baseline(
            np.asarray([4.0, 5.0, 6.0]), np.asarray([5.0, 5.0, 5.0])
        )
        self.assertTrue(np.all(np.isfinite(normalized)))
        np.testing.assert_allclose(normalized, [-1e12, 0.0, 1e12], rtol=1e-12, atol=1e-3)

    def test_level_one_limit_and_absolute_value_forms_match(self):
        """Звіряє перевищення верхньої/нижньої меж із критерієм через модуль."""
        rng = np.random.default_rng(41)
        for _ in range(500):
            mu = float(rng.normal())
            half_width = float(rng.uniform(0, 10))
            x = float(rng.normal() * 10)
            upper = mu + half_width
            lower = mu - half_width
            by_limits = (x > upper) or (x < lower)
            by_absolute_error = abs(x - mu) > half_width
            self.assertEqual(by_limits, by_absolute_error)

    def test_bidirectional_dfa_handles_nondivisible_window(self):
        """Перевіряє двонапрямний DFA на шумному тренді й некратних вікнах."""
        rng = np.random.default_rng(7)
        time = np.arange(103, dtype=float)
        signal = 0.03 * time + np.sin(time / 5) + rng.normal(0, 0.1, time.size)

        scales, fluctuations = dfa_fluctuation(signal, [4, 7, 9, 12, 20])

        self.assertGreaterEqual(scales.size, 2)
        self.assertTrue(np.all(np.isfinite(fluctuations)))
        self.assertTrue(np.all(fluctuations > 0))
        self.assertTrue(np.all(scales <= signal.size // 4))

    def test_ols_hurst_recovers_known_power_law(self):
        """Перевіряє, що МНК відновлює показник степеневого закону 0,7."""
        scales = np.asarray([4, 6, 9, 13, 20, 30], dtype=float)
        fluctuations = 2.7 * scales**0.7

        estimate = estimate_hurst_ols(scales, fluctuations, 0.1, 0.9)

        self.assertAlmostEqual(estimate, 0.7, places=12)

    def test_baseline_freezes_on_shift_and_recovers_after_quiet_run(self):
        """Перевіряє замороження еталона після зсуву та відновлення після спокою."""
        cfg = DualControlConfig(
            window_n=32,
            n1=8,
            n2=32,
            sigma_0=1.0,
            k_base=0.2,
            theta_ref=100.0,
            theta_multi=100.0,
            theta_crit=101.0,
            delta_f=100.0,
            k_rec=3,
        )
        scales = [2, 3, 4, 6, 8]
        baseline = 10.0 + 0.1 * np.sin(np.arange(32, dtype=float))
        state = DualControlState()
        initial = step_dual_control(float(baseline[-1]), baseline, scales, 0.0, state, cfg)
        self.assertFalse(initial["locked"])

        shifted = np.concatenate([baseline[:-1], [float(np.mean(baseline)) + 8.0]])
        shift_result = step_dual_control(float(shifted[-1]), shifted, scales, 0.0, state, cfg)
        self.assertTrue(shift_result["locked"])
        frozen_reference = state.mu_ref
        self.assertAlmostEqual(frozen_reference, float(np.mean(baseline)), places=10)

        continued_shift = np.full(32, float(np.mean(baseline)) + 8.0)
        continued_shift[-1] += 0.5
        still_locked = step_dual_control(
            float(continued_shift[-1]), continued_shift, scales, 0.0, state, cfg
        )
        self.assertTrue(still_locked["locked"])
        self.assertEqual(state.mu_ref, frozen_reference)

        state.s_cusum = 0.0
        state.r_rec = 0
        state.mu_ref = float(np.mean(baseline))
        state.h_ref = state.last_h
        state.locked = True
        quiet_result = None
        for _ in range(cfg.k_rec):
            quiet_result = step_dual_control(
                float(baseline[-1]), baseline, scales, 0.0, state, cfg
            )
        self.assertIsNotNone(quiet_result)
        self.assertFalse(quiet_result["locked"])
        self.assertAlmostEqual(state.mu_ref, float(np.mean(baseline)), places=10)

    def test_confirmation_requires_both_levels_or_critical_multiscale_gap(self):
        """Перевіряє AND-підтвердження та критичний обхідний поріг правила (15)."""
        cfg = DualControlConfig(
            window_n=32,
            n1=8,
            n2=32,
            theta_ref=100.0,
            theta_multi=10.0,
            theta_crit=11.0,
            delta_f=100.0,
        )
        scales = [2, 3, 4, 6, 8]
        window = 4.0 + np.sin(np.arange(32, dtype=float) / 3)

        # With quiet data and thresholds above, neither conjunctive path nor
        # critical path is active.
        quiet = step_dual_control(
            float(window[-1]), window, scales, 0.0, DualControlState(), cfg
        )
        self.assertEqual(quiet["d_t"], 0)

        # Exercise the actual decision helper with the complete truth table.
        for stat_alarm in (False, True):
            for fractal_alarm in (False, True):
                for critical in (False, True):
                    delta_multi = 0.3 if critical else 0.2
                    result = is_confirmed_alarm(
                        stat_alarm, fractal_alarm, delta_multi, theta_crit=0.25
                    )
                    expected = (stat_alarm and fractal_alarm) or critical
                    self.assertEqual(result, expected)


if __name__ == "__main__":
    """Дозволяє запускати тести напряму як окремий Python-файл."""
    unittest.main()
