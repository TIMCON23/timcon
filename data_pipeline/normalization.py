from __future__ import annotations

from typing import Any

import pandas as pd


def parse_absolute_timestamp(
    frame: pd.DataFrame,
    source_column: str,
    output_column: str = "timestamp_utc",
    fmt: str | None = None,
) -> pd.DataFrame:
    result = frame.copy()
    result[output_column] = pd.to_datetime(
        result[source_column],
        format=fmt,
        utc=True,
        errors="coerce",
    )
    return result


def relative_time_from_index(
    frame: pd.DataFrame,
    frequency_hz: float,
    output_column: str = "relative_time_s",
) -> pd.DataFrame:
    if frequency_hz <= 0:
        raise ValueError("frequency_hz must be positive")
    result = frame.copy()
    result[output_column] = result.groupby("instance_id").cumcount() / frequency_hz
    return result


def align_asof(
    left: pd.DataFrame,
    right: pd.DataFrame,
    left_on: str,
    right_on: str,
    tolerance_seconds: float,
) -> pd.DataFrame:
    if left_on not in left or right_on not in right:
        raise KeyError("Timestamp columns are required for asof alignment")
    tolerance = pd.Timedelta(seconds=tolerance_seconds)
    left_sorted = left.sort_values(left_on)
    right_sorted = right.sort_values(right_on)
    return pd.merge_asof(
        left_sorted,
        right_sorted,
        left_on=left_on,
        right_on=right_on,
        tolerance=tolerance,
        direction="backward",
    )

