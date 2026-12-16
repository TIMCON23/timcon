from __future__ import annotations

import math
from typing import Any

import pandas as pd

from data_pipeline.contracts import DatasetBundle, QualityReport


def build_quality_report(bundle: DatasetBundle) -> QualityReport:
    observations = bundle.observations
    report = QualityReport(row_count=len(observations))
    report.missing_fraction = {
        str(column): float(observations[column].isna().mean())
        for column in observations.columns
    }
    report.duplicate_rows = int(observations.duplicated().sum())

    if "timestamp_utc" in observations:
        timestamps = pd.to_datetime(observations["timestamp_utc"], utc=True, errors="coerce")
        report.duplicate_timestamps = int(timestamps.duplicated().sum())
        report.monotonic_timestamp = bool(timestamps.dropna().is_monotonic_increasing)
        valid = timestamps.dropna().sort_values()
        if len(valid) > 1:
            intervals = valid.diff().dropna().dt.total_seconds()
            report.interval_statistics["timestamp_utc"] = {
                "median_seconds": float(intervals.median()),
                "mean_seconds": float(intervals.mean()),
                "min_seconds": float(intervals.min()),
                "max_seconds": float(intervals.max()),
                "coefficient_of_variation": (
                    float(intervals.std() / intervals.mean())
                    if float(intervals.mean()) != 0
                    else None
                ),
            }

    report.errors.extend(bundle.validate_required_metadata())
    if not bundle.channels:
        report.errors.append("channels registry is empty")
    return report


def validate_bundle(bundle: DatasetBundle) -> dict[str, Any]:
    report = bundle.quality_report or build_quality_report(bundle)
    if bundle.labels is not None:
        forbidden = [
            name
            for name in ("label_class", "label_state", "label_anomaly")
            if name in bundle.labels.columns
        ]
        overlap = set(bundle.model_feature_names()).intersection(forbidden)
        if overlap:
            report.errors.append(
                "Labels must not be model features: " + ", ".join(sorted(overlap))
            )
    report.errors = list(dict.fromkeys(report.errors))
    bundle.quality_report = report
    return report.to_dict()
