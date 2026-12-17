from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass
class ChannelSpec:
    """Специфікація окремого вимірювального каналу або похідної ознаки."""

    channel_id: str
    canonical_name: str
    source_name: str
    quantity: str
    unit: str = "unknown"
    role: str = "feature"
    is_model_feature: bool = True
    sensor_type: str | None = None
    analyte: str | None = None
    semantic_verified: bool = False
    source_dataset: str | None = None
    source_kind: str | None = None
    expected_min: float | None = None
    expected_max: float | None = None
    unit_conversion: dict[str, Any] | None = None
    notes: str | None = None


@dataclass
class DatasetManifest:
    """Паспорт набору даних, включаючи записи походження (origin_records)."""

    dataset_id: str
    version: str
    adapter: str
    source_files: list[dict[str, Any]] = field(default_factory=list)
    license: str | None = None
    use_restrictions: list[str] = field(default_factory=list)
    source_kind_policy: str = "unknown"
    native_frequency_hz: float | None = None
    commit_sha: str | None = None
    # Зберігає окремі записи походження для кожного потоку (наприклад, 1-Гц процес і HF-агрегати).
    origin_records: list[dict[str, Any]] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "version": self.version,
            "adapter": self.adapter,
            "source_files": self.source_files,
            "license": self.license,
            "use_restrictions": self.use_restrictions,
            "source_kind_policy": self.source_kind_policy,
            "native_frequency_hz": self.native_frequency_hz,
            "commit_sha": self.commit_sha,
            "origin_records": self.origin_records,
            "extra": self.extra,
        }


@dataclass
class QualityReport:
    """Звіт якості та метрологічних/часових попереджень набору даних."""

    row_count: int
    missing_fraction: dict[str, float] = field(default_factory=dict)
    duplicate_rows: int = 0
    duplicate_timestamps: int = 0
    monotonic_timestamp: bool | None = None
    interval_statistics: dict[str, dict[str, float | int | None]] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "row_count": self.row_count,
            "missing_fraction": self.missing_fraction,
            "duplicate_rows": self.duplicate_rows,
            "duplicate_timestamps": self.duplicate_timestamps,
            "monotonic_timestamp": self.monotonic_timestamp,
            "interval_statistics": self.interval_statistics,
            "errors": self.errors,
            "warnings": self.warnings,
        }


@dataclass
class DatasetBundle:
    """Канонічний контейнер даних, міток, маніфесту, каналів і звіту якості."""

    observations: pd.DataFrame
    manifest: DatasetManifest
    channels: dict[str, ChannelSpec]
    labels: pd.DataFrame | None = None
    quality_report: QualityReport | None = None

    def model_feature_names(self) -> list[str]:
        return [
            channel_id
            for channel_id, channel in self.channels.items()
            if channel.role == "feature"
            and channel.is_model_feature
            and channel_id in self.observations.columns
        ]

    def validate_required_metadata(self) -> list[str]:
        """Перевіряє обов'язкові метадані рядків (узгоджено з CLI та валідатором)."""
        errors: list[str] = []
        for column in ("dataset_id", "instance_id", "entity_id", "source_kind", "sample_index"):
            if column not in self.observations.columns:
                errors.append(f"observations must contain {column}")
        return errors