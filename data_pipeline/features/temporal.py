from __future__ import annotations

import numpy as np
from scipy import stats


def insufficient_result(status: str = "insufficient_data") -> dict[str, object]:
    return {
        "value": float("nan"),
        "status": status,
        "fit_r_squared": float("nan"),
    }


def rs_hurst(values: np.ndarray, scales: list[int] | None = None) -> dict[str, object]:
    series = np.asarray(values, dtype=float)
    series = series[np.isfinite(series)]
    if series.size < 16:
        return insufficient_result()
    if scales is None:
        scales = [size for size in (4, 8, 16, 32, 64) if size * 2 <= series.size]
    if len(scales) < 4:
        return insufficient_result()

    rs_values = []
    valid_scales = []
    for scale in scales:
        ratios = []
        for start in range(0, len(series) - scale + 1, scale):
            segment = series[start:start + scale]
            if len(segment) < scale:
                continue
            mean = segment.mean()
            cumulative = np.cumsum(segment - mean)
            spread = np.max(cumulative) - np.min(cumulative)
            deviation = np.std(segment, ddof=1)
            if deviation > 0:
                ratios.append(spread / deviation)
        if ratios:
            rs_values.append(float(np.mean(ratios)))
            valid_scales.append(scale)

    if len(valid_scales) < 4:
        return insufficient_result()
    log_x = np.log(valid_scales)
    log_y = np.log(rs_values)
    slope, _, _, _, _ = stats.linregress(log_x, log_y)
    r_squared = float(np.corrcoef(log_x, log_y)[0, 1] ** 2)
    return {
        "value": float(slope),
        "status": "measured",
        "fit_r_squared": r_squared,
    }


def dfa_exponent(values: np.ndarray, scales: list[int] | None = None) -> dict[str, object]:
    series = np.asarray(values, dtype=float)
    series = series[np.isfinite(series)]
    if series.size < 16:
        return insufficient_result()
    if scales is None:
        scales = [size for size in (4, 8, 16, 32, 64) if size * 2 <= series.size]
    if len(scales) < 4:
        return insufficient_result()

    fluctuation = []
    valid_scales = []
    for scale in scales:
        local = []
        cumulative = np.cumsum(series - series.mean())
        for start in range(0, len(cumulative) - scale + 1, scale):
            segment = cumulative[start:start + scale]
            x = np.arange(scale)
            fitted = np.polyval(np.polyfit(x, segment, 1), x)
            local.append(float(np.mean((segment - fitted) ** 2)))
        if local:
            fluctuation.append(float(np.sqrt(np.mean(local))))
            valid_scales.append(scale)
    if len(valid_scales) < 4:
        return insufficient_result()

    exponent, _, _, _, _ = stats.linregress(np.log(valid_scales), np.log(fluctuation))
    r_squared = float(np.corrcoef(np.log(valid_scales), np.log(fluctuation))[0, 1] ** 2)
    return {
        "value": float(exponent),
        "status": "measured",
        "fit_r_squared": r_squared,
    }

