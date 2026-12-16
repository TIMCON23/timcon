from __future__ import annotations

import pandas as pd


def cross_channel_correlation(
    frame: pd.DataFrame,
    channel_names: list[str],
    window_size: int,
) -> pd.DataFrame:
    if window_size < 2:
        raise ValueError("window_size must be at least 2")
    result = frame.copy()
    available = [name for name in channel_names if name in frame]
    if len(available) < 2:
        return result
    for left_index, left in enumerate(available):
        for right in available[left_index + 1:]:
            result[f"{left}__corr__{right}"] = (
                result[left].rolling(window_size, min_periods=window_size).corr(
                    result[right].rolling(window_size, min_periods=window_size)
                )
            )
    return result
