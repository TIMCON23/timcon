"""Streaming dual-control detector with DFA based fractal correction.

This implementation follows ``timcon_dual_control_formulas_spec.md``. It is
kept separate from the legacy benchmark detector so existing benchmark
semantics and saved result comparisons are not silently changed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class DualControlConfig:
    window_n: int = 120
    n1: int = 30
    n2: int = 120
    sigma_0: float = 1.0
    k_base: float = 2.5
    alpha: float = 0.0
    gamma: float = 3.0
    h_min: float = 0.1
    h_max: float = 0.9
    theta_ref: float = 0.15
    theta_multi: float = 0.15
    theta_crit: float = 0.35
    delta_f: float = 0.25
    eps_s: float = 1e-6
    k_rec: int = 10
    dfa_mode: str = "bidirectional"
    reset_cusum_on_confirm: bool = False

    def __post_init__(self) -> None:
        if self.window_n < 2:
            raise ValueError("window_n must be at least 2")
        if self.n1 < 2 or self.n2 < 2:
            raise ValueError("n1 and n2 must be at least 2")
        if self.sigma_0 <= 0 or not np.isfinite(self.sigma_0):
            raise ValueError("sigma_0 must be finite and positive")
        if self.k_base <= 0 or not np.isfinite(self.k_base):
            raise ValueError("k_base must be finite and positive")
        if self.alpha < 0 or not np.isfinite(self.alpha):
            raise ValueError("alpha must be finite and nonnegative")
        if self.gamma <= 0 or not np.isfinite(self.gamma):
            raise ValueError("gamma must be finite and positive")
        if not (0 < self.h_min < self.h_max < 1):
            raise ValueError("Hurst limits must satisfy 0 < h_min < h_max < 1")
        for name in ("theta_ref", "theta_multi", "theta_crit", "delta_f", "eps_s"):
            value = getattr(self, name)
            if value < 0 or not np.isfinite(value):
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.theta_crit <= self.theta_multi:
            raise ValueError("theta_crit must be greater than theta_multi")
        if self.k_rec < 1 or self.eps_s < 0:
            raise ValueError("k_rec must be positive and eps_s nonnegative")
        if self.dfa_mode not in {"forward", "bidirectional"}:
            raise ValueError("dfa_mode must be 'forward' or 'bidirectional'")


@dataclass
class DualControlState:
    mu_ref: float | None = None
    h_ref: float | None = None
    locked: bool = False
    s_cusum: float = 0.0
    r_rec: int = 0
    last_mu: float | None = None
    last_h: float | None = None


def _as_finite_1d(values: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} must be a nonempty one-dimensional array")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def normalize_against_baseline(
    values: np.ndarray, baseline: np.ndarray, epsilon: float = 1e-12
) -> np.ndarray:
    """Min-max normalize using the baseline range, with a degenerate-range guard."""
    x = _as_finite_1d(values, "values")
    reference = _as_finite_1d(baseline, "baseline")
    if epsilon <= 0 or not np.isfinite(epsilon):
        raise ValueError("epsilon must be finite and positive")
    low = float(np.min(reference))
    span = float(np.max(reference) - low)
    return (x - low) / (span + epsilon)


def dfa_fluctuation(
    window: np.ndarray,
    scales: list[int] | np.ndarray,
    mode: str = "bidirectional",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute linearly detrended DFA fluctuations, including the tail blocks.

    Forward blocks tile the profile from the beginning. Backward blocks tile
    from the end, so samples left over by ``n % scale`` are not systematically
    discarded in both directions.
    """
    x = _as_finite_1d(window, "window")
    if mode not in {"forward", "bidirectional"}:
        raise ValueError("mode must be 'forward' or 'bidirectional'")
    n = x.size
    if n < 4:
        return np.array([], dtype=float), np.array([], dtype=float)
    mu = float(np.mean(x))
    profile = np.cumsum(x - mu)
    valid_scales: list[int] = []
    fluctuations: list[float] = []

    for raw_scale in scales:
        scale = int(raw_scale)
        if scale < 2 or scale > n // 4:
            continue
        n_segments = n // scale
        if n_segments < 1:
            continue
        time = np.arange(scale, dtype=float)

        def mse_for(segments: np.ndarray) -> float:
            # Rows are segments; np.polyfit expects samples along axis 0.
            coeffs = np.polyfit(time, segments.T, deg=1)
            trends = coeffs[0][None, :] * time[:, None] + coeffs[1][None, :]
            residual = segments.T - trends
            return float(np.mean(residual * residual))

        used = n_segments * scale
        forward = profile[:used].reshape(n_segments, scale)
        mse_forward = mse_for(forward)
        if mode == "bidirectional":
            backward = profile[n - used :].reshape(n_segments, scale)
            mse_backward = mse_for(backward)
            fluctuation = float(np.sqrt(0.5 * (mse_forward + mse_backward)))
        else:
            fluctuation = float(np.sqrt(mse_forward))

        if np.isfinite(fluctuation) and fluctuation > 0:
            valid_scales.append(scale)
            fluctuations.append(fluctuation)

    return np.asarray(valid_scales, dtype=float), np.asarray(fluctuations, dtype=float)


def estimate_hurst_ols(
    scales: np.ndarray, f_vals: np.ndarray, h_min: float = 0.1, h_max: float = 0.9
) -> float:
    """Estimate H as the OLS slope of log F(s) on log s, then clip it."""
    scale_values = np.asarray(scales, dtype=float)
    fluctuation_values = np.asarray(f_vals, dtype=float)
    if scale_values.ndim != 1 or fluctuation_values.ndim != 1:
        raise ValueError("scales and f_vals must be one-dimensional")
    if scale_values.size != fluctuation_values.size:
        raise ValueError("scales and f_vals must have equal lengths")
    if not (0 < h_min < h_max < 1):
        raise ValueError("Hurst limits must satisfy 0 < h_min < h_max < 1")

    valid = (
        np.isfinite(scale_values)
        & np.isfinite(fluctuation_values)
        & (scale_values > 0)
        & (fluctuation_values > 0)
    )
    scale_values = scale_values[valid]
    fluctuation_values = fluctuation_values[valid]
    if scale_values.size < 2:
        return 0.5 * (h_min + h_max)
    log_s = np.log(scale_values)
    log_f = np.log(fluctuation_values)
    centered_s = log_s - np.mean(log_s)
    denominator = float(np.dot(centered_s, centered_s))
    if denominator <= np.finfo(float).eps:
        return 0.5 * (h_min + h_max)
    slope = float(np.dot(centered_s, log_f - np.mean(log_f)) / denominator)
    return float(np.clip(slope, h_min, h_max))


def is_confirmed_alarm(
    stat_alarm: int | bool,
    fractal_alarm: int | bool,
    delta_h_multi: float,
    theta_crit: float,
) -> bool:
    """Equation (15): AND verification, or the critical multiscale override."""
    return (bool(stat_alarm) and bool(fractal_alarm)) or delta_h_multi > theta_crit


def _estimate_window_hurst(
    window: np.ndarray, scales: list[int], config: DualControlConfig
) -> tuple[float, np.ndarray, np.ndarray]:
    eligible_scales = [s for s in scales if 2 <= int(s) <= len(window) // 4]
    s_values, f_values = dfa_fluctuation(window, eligible_scales, config.dfa_mode)
    hurst = estimate_hurst_ols(s_values, f_values, config.h_min, config.h_max)
    return hurst, s_values, f_values


def step_dual_control(
    x_t: float,
    window: np.ndarray,
    scales: list[int],
    c0: float,
    state: DualControlState,
    config: DualControlConfig,
) -> dict[str, Any]:
    """Consume one measurement and update the dual-control streaming state.

    ``window`` must contain observations up to and including ``x_t``. During
    startup, pass the available prefix (minimum two observations).
    """
    if not np.isfinite(x_t) or not np.isfinite(c0):
        raise ValueError("x_t and c0 must be finite")
    observations = _as_finite_1d(window, "window")
    if observations.size < 2:
        raise ValueError("window must contain at least two observations")
    if not np.isclose(observations[-1], x_t, rtol=1e-10, atol=1e-12):
        raise ValueError("window must end with x_t")

    mu_t = float(np.mean(observations))
    h_t, s_values, f_values = _estimate_window_hurst(observations, scales, config)
    if state.mu_ref is None:
        state.mu_ref = mu_t
        state.h_ref = h_t
    if state.h_ref is None:
        state.h_ref = h_t

    locked_prev = state.locked
    mu_eff = float(state.mu_ref) if locked_prev else mu_t
    h_eff = float(state.h_ref) if locked_prev else h_t
    k_h = config.k_base / (1.0 + config.alpha * abs(h_eff - 0.5))
    b_t = float(k_h * config.sigma_0 * (observations.size ** (h_eff - 0.5)))
    if not np.isfinite(b_t) or b_t < 0:
        raise ArithmeticError("fractal threshold half-width must be finite and nonnegative")

    t_upper = mu_eff + b_t
    t_lower = mu_eff - b_t
    c1 = int((x_t > t_upper) or (x_t < t_lower))
    h_cusum = config.gamma * config.sigma_0
    s_t = max(0.0, state.s_cusum + abs(x_t - mu_eff) - b_t)
    a_stat = int(s_t > h_cusum)

    # The scale residual uses the largest actual DFA scale, not an extrapolated
    # F(n) value: the supplied scale set only reaches n/4.
    if f_values.size:
        largest_idx = int(np.argmax(s_values))
        scale_for_residual = float(s_values[largest_idx])
        fluctuation_for_residual = float(f_values[largest_idx])
        delta_f_scale = abs(
            np.log(fluctuation_for_residual)
            - h_t * np.log(scale_for_residual)
            - c0
        )
    else:
        delta_f_scale = float("inf")

    w_n1 = observations[-min(observations.size, config.n1) :]
    w_n2 = observations[-min(observations.size, config.n2) :]
    h_n1, _, _ = _estimate_window_hurst(w_n1, scales, config)
    h_n2, _, _ = _estimate_window_hurst(w_n2, scales, config)
    delta_h_multi = abs(h_n1 - h_n2)
    delta_h_ref = abs(h_t - float(state.h_ref))
    f2_flag = int(
        delta_h_ref > config.theta_ref
        or delta_h_multi > config.theta_multi
        or delta_f_scale > config.delta_f
    )
    d_t = int(is_confirmed_alarm(a_stat, f2_flag, delta_h_multi, config.theta_crit))

    r_t = state.r_rec + 1 if c1 == 0 and f2_flag == 0 else 0
    if c1 == 1 or d_t == 1:
        locked_new = True
        if not locked_prev:
            state.mu_ref = state.last_mu if state.last_mu is not None else mu_t
            state.h_ref = state.last_h if state.last_h is not None else h_t
    elif (
        locked_prev
        and d_t == 0
        and s_t <= config.eps_s
        and r_t >= config.k_rec
    ):
        locked_new = False
        # Re-anchor the baseline on the recovered regime as specified.
        state.mu_ref = mu_t
        state.h_ref = h_t
    else:
        locked_new = locked_prev

    if d_t == 1 and config.reset_cusum_on_confirm:
        s_t = 0.0
    state.s_cusum = s_t
    state.r_rec = r_t
    state.locked = locked_new
    state.last_mu = mu_t
    state.last_h = h_t

    return {
        "mu_t": mu_t,
        "mu_eff": mu_eff,
        "h_t": h_t,
        "h_eff": h_eff,
        "b_t": b_t,
        "t_lower": t_lower,
        "t_upper": t_upper,
        "c1": c1,
        "s_cusum": s_t,
        "a_stat": a_stat,
        "f2_flag": f2_flag,
        "delta_h_ref": delta_h_ref,
        "delta_h_multi": delta_h_multi,
        "delta_f_scale": delta_f_scale,
        "d_t": d_t,
        "locked": locked_new,
        "r_rec": r_t,
    }
