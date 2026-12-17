"""
Double Control Method with Fractal Correction
Метод подвійного контролю з фрактальною корекцією

Implementation of the three-level anomaly detection system:
- Level 0 (Pre-alarm): ΔH(t) + CUSUM on H(t)
- Level 1 (Local): Fractal threshold exceedance
- Level 2 (Fluctuation): F(n) deviation from n^H

Author: Середюк О.Є., Труфан М.М.
Date: 10 квітня 2026
"""
"""
Внесено зміни для бенчмарків:
Double Control Method with Fractal Correction
Метод подвійного контролю з фрактальною корекцією (каузальна версія для бенчмарків).

Зміни:
- Прибрано глобальний/майбутній витік у SlidingWindowHurst за замовчуванням (causal=True).
- Додано захист від вироджених сегментів та нульової дисперсії у DFA і CUSUM.
- Виправлено індексацію рівнів 0/1/2 та додано явну підтримку Random Walk / LRD контролю.
"""

from __future__ import annotations

import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


class DetrendedFluctuationAnalysis:
    """DFA з налаштовуваними масштабами та порядком поліноміального детрендування."""

    def __init__(self, min_scale: int = 4, max_scale: int | None = None, step: int = 5, poly_order: int = 1):
        self.min_scale = max(4, int(min_scale))
        self.max_scale = max_scale
        self.step = max(1, int(step))
        self.poly_order = max(1, int(poly_order))

    def compute(self, signal: np.ndarray, return_fit: bool = False):
        x = np.asarray(signal, dtype=float)
        n_total = len(x)
        if n_total < self.min_scale * 2:
            empty = np.array([], dtype=float)
            return (empty, empty, 0.5, {"scales_valid": empty, "fluc_valid": empty}) if return_fit else (empty, empty, 0.5)

        upper_scale = self.max_scale if self.max_scale is not None else max(self.min_scale + self.step, n_total // 4)
        upper_scale = min(upper_scale, max(self.min_scale, n_total // 2))

        centered = x - np.nanmean(x)
        profile = np.cumsum(np.nan_to_num(centered, nan=0.0))

        scales = np.arange(self.min_scale, upper_scale + 1, self.step, dtype=int)
        fluctuations = np.full(len(scales), np.nan, dtype=float)

        for idx, scale in enumerate(scales):
            n_windows = n_total // scale
            if n_windows < 2:
                continue
            trimmed = profile[: n_windows * scale].reshape(n_windows, scale)
            t = np.arange(scale, dtype=float)
            rms = np.empty(n_windows, dtype=float)
            for w in range(n_windows):
                seg = trimmed[w]
                deg = min(self.poly_order, scale - 1)
                coeffs = np.polyfit(t, seg, deg)
                trend = np.polyval(coeffs, t)
                rms[w] = np.sqrt(np.mean((seg - trend) ** 2))
            fluctuations[idx] = float(np.sqrt(np.mean(rms ** 2)))

        valid = np.isfinite(fluctuations) & (fluctuations > 0)
        scales_valid = scales[valid]
        fluc_valid = fluctuations[valid]

        if len(scales_valid) < 2:
            fit_info = {"scales_valid": scales_valid, "fluc_valid": fluc_valid}
            return (scales, fluctuations, 0.5, fit_info) if return_fit else (scales, fluctuations, 0.5)

        log_s = np.log(scales_valid.astype(float))
        log_f = np.log(fluc_valid.astype(float))
        slope, intercept = np.polyfit(log_s, log_f, 1)
        hurst_exp = float(np.clip(slope, 0.05, 1.5))

        if return_fit:
            corr = np.corrcoef(log_s, log_f)[0, 1] if len(log_s) > 1 else 0.0
            fit_info = {
                "scales_valid": scales_valid,
                "fluc_valid": fluc_valid,
                "log_s": log_s,
                "log_f": log_f,
                "slope": float(slope),
                "intercept": float(intercept),
                "r_squared": float(corr ** 2) if np.isfinite(corr) else 0.0,
            }
            return scales, fluctuations, hurst_exp, fit_info

        return scales, fluctuations, hurst_exp


class SlidingWindowHurst:
    """Ковзна оцінка показника Херста; за замовчуванням каузальна (без заглядання в майбутнє)."""

    def __init__(self, window_size: int = 200, step: int = 50, dfa_params: dict | None = None, causal: bool = True):
        self.window_size = int(window_size)
        self.step = max(1, int(step))
        self.causal = bool(causal)
        self.dfa = DetrendedFluctuationAnalysis(**(dfa_params or {}))

    def compute(self, signal: np.ndarray) -> pd.Series:
        x = np.asarray(signal, dtype=float)
        n_total = len(x)
        if n_total < self.window_size:
            _, _, h = self.dfa.compute(x)
            return pd.Series([h], index=[max(0, n_total - 1)])

        hurst_values: list[float] = []
        indices: list[int] = []

        for end in range(self.window_size, n_total + 1, self.step):
            start = end - self.window_size
            _, _, h = self.dfa.compute(x[start:end])
            hurst_values.append(h)
            # У каузальному режимі мітка відповідає правому краю вікна (моменту часу end - 1).
            indices.append(end - 1 if self.causal else start + self.window_size // 2)

        return pd.Series(hurst_values, index=indices, dtype=float)


class CUSUMDetector:
    """CUSUM-детектор змін із захистом від виродженого std."""

    def __init__(self, threshold: float = 5.0, drift: float = 0.5):
        self.threshold = float(threshold)
        self.drift = float(drift)

    def detect(self, signal: np.ndarray) -> np.ndarray:
        x = np.asarray(signal, dtype=float)
        if len(x) == 0:
            return np.array([], dtype=int)
        mean_val = float(np.mean(x))
        std_val = float(np.std(x))
        z = (x - mean_val) / (std_val if std_val > 1e-10 else 1.0)

        s_pos = np.zeros(len(x), dtype=float)
        s_neg = np.zeros(len(x), dtype=float)
        for i in range(1, len(x)):
            s_pos[i] = max(0.0, s_pos[i - 1] + z[i] - self.drift)
            s_neg[i] = max(0.0, s_neg[i - 1] - z[i] - self.drift)

        return ((s_pos > self.threshold) | (s_neg > self.threshold)).astype(int)


class DoubleControlFractal:
    """Трирівневий метод подвійного контролю з фрактальною корекцією та контролем Random Walk."""

    def __init__(
        self,
        window_size: int = 200,
        hurst_step: int = 50,
        k: float = 3.0,
        cusum_threshold: float = 5.0,
        cusum_drift: float = 0.5,
        n_min: int = 10,
        n_max: int = 100,
        voting_mode: str = "majority",
        causal: bool = True,
        freeze_on_step: bool = True,
    ):
        self.window_size = int(window_size)
        self.hurst_step = max(1, int(hurst_step))
        self.k = float(k)
        self.n_min = int(n_min)
        self.n_max = int(n_max)
        self.voting_mode = voting_mode
        self.causal = bool(causal)
        self.freeze_on_step = bool(freeze_on_step)

        self.hurst_estimator = SlidingWindowHurst(window_size=window_size, step=hurst_step, causal=causal)
        self.cusum = CUSUMDetector(threshold=cusum_threshold, drift=cusum_drift)
        self.dfa = DetrendedFluctuationAnalysis()

        self.base_mu: float | None = None
        self.base_sigma: float | None = None
        self.hurst_series: pd.Series | None = None
        self.level0_alarms: np.ndarray | None = None
        self.level1_alarms: np.ndarray | None = None
        self.level2_alarms: np.ndarray | None = None
        self.frozen_mask: np.ndarray | None = None
        self.final_alarms: np.ndarray | None = None

    def fit_normal(self, normal_signal: np.ndarray) -> None:
        seg = np.asarray(normal_signal, dtype=float)
        self.base_mu = float(np.mean(seg))
        std_val = float(np.std(seg))
        self.base_sigma = std_val if std_val > 1e-10 else 1.0

    def compute_fractal_threshold(self, hurst_val: float) -> tuple[float, float]:
        if self.base_mu is None or self.base_sigma is None:
            raise ValueError("Must call fit_normal() first")
        scales = np.arange(self.n_min, self.n_max + 1, dtype=float)
        max_scaling = float(np.max(scales ** (hurst_val - 0.5)))
        delta = self.k * self.base_sigma * max_scaling
        return self.base_mu + delta, self.base_mu - delta

    def level0_prealarm(self, signal: np.ndarray) -> np.ndarray:
        x = np.asarray(signal, dtype=float)
        self.hurst_series = self.hurst_estimator.compute(x)
        delta_h = self.hurst_series.diff().abs().fillna(0.0)
        cusum_alarms = self.cusum.detect(self.hurst_series.to_numpy(dtype=float))

        thr = float(delta_h.quantile(0.95)) * 1.5 if len(delta_h) > 0 else np.inf
        delta_alarms = (delta_h > thr).astype(int).to_numpy()

        level0 = np.zeros(len(x), dtype=int)
        idx_arr = self.hurst_series.index.to_numpy(dtype=int)
        for i, pos in enumerate(idx_arr):
            if 0 <= pos < len(x):
                level0[pos] = max(level0[pos], int(delta_alarms[i]), int(cusum_alarms[i]))

        # Протягуємо попередження каузально вперед лише на крок вікна, якщо потрібно.
        if self.causal and len(idx_arr) > 1:
            for i in range(1, len(idx_arr)):
                prev_pos = max(0, idx_arr[i - 1])
                curr_pos = min(len(x), idx_arr[i])
                if level0[prev_pos] == 1:
                    level0[prev_pos:curr_pos] = np.maximum(level0[prev_pos:curr_pos], 1)

        self.level0_alarms = level0
        return level0

    def level1_local(self, signal: np.ndarray) -> np.ndarray:
        x = np.asarray(signal, dtype=float)
        if self.base_sigma is None:
            raise ValueError("Must call fit_normal() first")

        level1 = np.zeros(len(x), dtype=int)
        frozen = np.zeros(len(x), dtype=bool)
        freeze_left = 0

        for end in range(self.window_size, len(x) + 1, self.hurst_step):
            start = end - self.window_size
            seg = x[start:end]
            _, _, h_local = self.dfa.compute(seg)
            upper, lower = self.compute_fractal_threshold(h_local)

            # Захист від замороження буфера при різкому ступінчастому зсуві.
            if self.freeze_on_step and start > 0:
                jump = abs(float(x[start] - x[start - 1]))
                if jump > 4.5 * self.base_sigma:
                    freeze_left = max(freeze_left, self.hurst_step)

            if freeze_left > 0:
                frozen[start:end] = True
                freeze_left -= 1
                continue

            exceeds = ((seg > upper) | (seg < lower)).astype(int)
            level1[start:end] = np.maximum(level1[start:end], exceeds)

        self.frozen_mask = frozen
        self.level1_alarms = level1
        return level1

    def level2_fluctuation(self, signal: np.ndarray) -> np.ndarray:
        x = np.asarray(signal, dtype=float)
        level2 = np.zeros(len(x), dtype=int)

        for end in range(self.window_size, len(x) + 1, self.hurst_step):
            start = end - self.window_size
            seg = x[start:end]
            scales, fluc, h_est = self.dfa.compute(seg)
            valid = np.isfinite(fluc) & (fluc > 0)
            if np.sum(valid) < 2:
                continue
            s_v = scales[valid].astype(float)
            f_v = fluc[valid].astype(float)
            log_expected = h_est * np.log(s_v) + np.mean(np.log(f_v) - h_est * np.log(s_v))
            expected = np.exp(log_expected)
            deviation = np.abs(f_v - expected) / (expected + 1e-10)
            if float(np.mean(deviation)) > 0.2:
                level2[start:end] = 1

        self.level2_alarms = level2
        return level2

    def combine_levels(self, mode: str | None = None) -> np.ndarray:
        mode = mode or self.voting_mode
        if self.level0_alarms is None or self.level1_alarms is None or self.level2_alarms is None:
            raise ValueError("Must run all levels before combining")
        alarm_sum = self.level0_alarms + self.level1_alarms + self.level2_alarms
        if mode == "majority":
            final = (alarm_sum >= 2).astype(int)
        elif mode == "and":
            final = (alarm_sum == 3).astype(int)
        elif mode == "or":
            final = (alarm_sum >= 1).astype(int)
        else:
            raise ValueError(f"Unknown voting mode: {mode}")
        self.final_alarms = final
        return final

    def detect(self, signal: np.ndarray, normal_segment: np.ndarray | None = None, return_details: bool = False):
        x = np.asarray(signal, dtype=float)
        if normal_segment is not None:
            self.fit_normal(normal_segment)
        elif self.base_sigma is None:
            self.fit_normal(x[: max(1, len(x) // 5)])

        self.level0_prealarm(x)
        self.level1_local(x)
        self.level2_fluctuation(x)
        alarms = self.combine_levels()

        if return_details:
            return alarms.copy(), {
                "level0": self.level0_alarms.copy(),
                "level1": self.level1_alarms.copy(),
                "level2": self.level2_alarms.copy(),
                "frozen_mask": self.frozen_mask.copy() if self.frozen_mask is not None else np.zeros(len(x), dtype=bool),
                "final": self.final_alarms.copy(),
                "hurst_series": self.hurst_series,
            }
        return alarms.copy()

    def get_lead_time(self, true_attack_start: int, tolerance: int = 100) -> int | None:
        if self.level0_alarms is None:
            raise ValueError("Must run detection first")
        s = max(0, true_attack_start - tolerance)
        e = min(len(self.level0_alarms), true_attack_start + tolerance)
        hits = np.where(self.level0_alarms[s:e] == 1)[0]
        if len(hits) == 0:
            return None
        return int((hits[0] + s) - true_attack_start)


class MetricsCalculator:
    """Метрики виявлення (точкові та подієві)."""

    @staticmethod
    def point_metrics(predicted: np.ndarray, actual: np.ndarray, tolerance: int = 0) -> tuple[float, float, float]:
        pred = np.asarray(predicted, dtype=int)
        act = np.asarray(actual, dtype=int)
        m = min(len(pred), len(act))
        pred, act = pred[:m], act[:m]

        if tolerance > 0:
            expanded = np.zeros_like(act)
            for idx in np.where(act == 1)[0]:
                expanded[max(0, idx - tolerance) : min(len(expanded), idx + tolerance + 1)] = 1
            act = expanded

        tp = int(np.sum((pred == 1) & (act == 1)))
        fp = int(np.sum((pred == 1) & (act == 0)))
        fn = int(np.sum((pred == 0) & (act == 1)))

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        return precision, recall, f1