from __future__ import annotations

from typing import Any

import pandas as pd

from data_pipeline.contracts import DatasetBundle, QualityReport


def build_quality_report(bundle: DatasetBundle) -> QualityReport:
    """Формує звіт якості з перевіркою інтервалів дискретизації та статусу реконструкції."""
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
            mean_s = float(intervals.mean())
            report.interval_statistics["timestamp_utc"] = {
                "median_seconds": float(intervals.median()),
                "mean_seconds": mean_s,
                "min_seconds": float(intervals.min()),
                "max_seconds": float(intervals.max()),
                "coefficient_of_variation": (
                    float(intervals.std() / mean_s) if mean_s != 0 else None
                ),
            }

    report.errors.extend(bundle.validate_required_metadata())
    if not bundle.channels:
        report.errors.append("channels registry is empty")

    # Попередження про нерівномірний крок: критично для DFA та оцінки показника Херста.
    interval_stats = report.interval_statistics.get("timestamp_utc")
    if interval_stats:
        cv = interval_stats.get("coefficient_of_variation")
        if isinstance(cv, (int, float)) and cv > 0.05:
            report.warnings.append("non_uniform_sampling_intervals")

    # Явна позначка для реконструйованих рядів, щоб не змішувати їх із сирими вимірюваннями.
    manifest_extra = bundle.manifest.extra or {}
    is_reconstructed = (
        bundle.manifest.source_kind_policy == "reconstructed"
        or manifest_extra.get("data_origin") == "reconstructed"
        or any(bool(rec.get("is_reconstructed")) for rec in bundle.manifest.origin_records)
    )
    if is_reconstructed:
        report.warnings.append(
            "reconstructed_series_present_treat_separately_from_raw_sensor"
        )

    report.errors = list(dict.fromkeys(report.errors))
    report.warnings = list(dict.fromkeys(report.warnings))
    return report


def validate_bundle(bundle: DatasetBundle) -> dict[str, Any]:
    """Валідує бандл, захищає від витоку міток у модельні ознаки та зберігає звіт."""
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
    report.warnings = list(dict.fromkeys(report.warnings))
    bundle.quality_report = report
    return report.to_dict()