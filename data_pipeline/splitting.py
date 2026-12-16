from __future__ import annotations

from typing import Any

import pandas as pd


def chronological_entity_split(
    observations: pd.DataFrame,
    group_column: str = "entity_id",
    train_fraction: float = 0.60,
    validation_fraction: float = 0.20,
    random_seed: int = 42,
) -> dict[str, pd.DataFrame]:
    if train_fraction + validation_fraction >= 1:
        raise ValueError("train_fraction + validation_fraction must be less than 1")
    if group_column not in observations:
        raise KeyError(f"Missing split group column: {group_column}")

    groups = list(observations[group_column].dropna().unique())
    if not groups:
        raise ValueError("No groups available for split")

    # Deterministic group holdout; groups are never mixed across partitions.
    test_count = max(1, round(len(groups) * (1 - train_fraction - validation_fraction)))
    train_count = max(1, len(groups) - test_count)
    validation_count = max(0, train_count - round(len(groups) * train_fraction))
    train_groups = groups[: max(1, len(groups) - test_count - validation_count)]
    validation_groups = groups[len(train_groups):len(train_groups) + validation_count]
    test_groups = groups[len(train_groups) + validation_count:]

    def select(selected: list[Any]) -> pd.DataFrame:
        subset = observations[observations[group_column].isin(selected)].copy()
        if "timestamp_utc" in subset:
            subset = subset.sort_values(
                ["entity_id", "timestamp_utc", "instance_id", "sample_index"],
                kind="stable",
            )
        else:
            subset = subset.sort_values(
                ["entity_id", "instance_id", "sample_index"],
                kind="stable",
            )
        return subset

    return {
        "train": select(train_groups),
        "validation": select(validation_groups),
        "test": select(test_groups),
    }
