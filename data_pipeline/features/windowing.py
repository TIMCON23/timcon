from __future__ import annotations

import pandas as pd


def rolling_features(
    frame: pd.DataFrame,
    feature_names: list[str],
    window_size: int,
    step: int = 1,
) -> pd.DataFrame:
    if window_size < 2:
        raise ValueError("window_size must be at least 2")
    if step < 1:
        raise ValueError("step must be positive")

    result = frame.copy()
    for name in feature_names:
        if name not in result:
            continue
        series = result[name]
        result[f"{name}_rolling_mean"] = series.rolling(window_size, min_periods=window_size).mean()
        result[f"{name}_rolling_std"] = series.rolling(window_size, min_periods=window_size).std()
        result[f"{name}_lag1"] = series.shift(1)
        result[f"{name}_difference1"] = series.diff(1)
    return result.iloc[::step].copy()

