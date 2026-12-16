from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from data_pipeline.adapters.base import DatasetAdapter
from data_pipeline.contracts import ChannelSpec, DatasetBundle, DatasetManifest
from data_pipeline.provenance import inventory_files
from data_pipeline.validation import validate_bundle


class UCI270Adapter(DatasetAdapter):
    dataset_id = "uci270"

    def inspect(self, source: Path, config: dict[str, Any]) -> dict[str, Any]:
        files = sorted(path for path in source.rglob("*") if path.is_file()) if source.is_dir() else [source]
        if not files:
            raise FileNotFoundError(f"No UCI270 batch files found at {source}")
        previews = []
        for path in files[:10]:
            with path.open("r", encoding="utf-8", errors="replace") as handle:
                previews.append({
                    "path": str(path),
                    "line_preview": handle.readline().strip()[:200],
                })
        return {"files": inventory_files(files), "previews": previews}

    def load(self, source: Path, config: dict[str, Any]) -> dict[str, Any]:
        files = sorted(path for path in source.rglob("*") if path.is_file()) if source.is_dir() else [source]
        if not files:
            raise FileNotFoundError(f"No UCI270 batch files found at {source}")
        rows = []
        for batch_index, path in enumerate(files):
            with path.open("r", encoding="utf-8", errors="replace") as handle:
                for line_index, line in enumerate(handle):
                    parts = line.strip().split()
                    if not parts:
                        continue
                    target = parts[0]
                    features: dict[str, float] = {}
                    for item in parts[1:]:
                        if ":" not in item:
                            continue
                        column, value = item.split(":", 1)
                        features[f"feature_{int(column):03d}"] = float(value)
                    rows.append({
                        "target_or_context": target,
                        "time_batch_id": batch_index + 1,
                        "__instance_id": f"batch_{batch_index + 1}",
                        "__line_index": line_index,
                        **features,
                    })
        if not rows:
            raise ValueError(f"No UCI270 LibSVM-like rows found at {source}")
        return {
            "observations": pd.DataFrame(rows),
            "source_files": inventory_files(files),
        }

    def normalize(self, raw: Any, config: dict[str, Any]) -> DatasetBundle:
        frame = raw["observations"].copy()
        frame["dataset_id"] = "uci270"
        frame["instance_id"] = frame["__instance_id"]
        frame["entity_id"] = "gas_sensor_array"
        frame["source_kind"] = "laboratory"
        frame["sample_index"] = frame.groupby("time_batch_id").cumcount()
        frame["relative_time_s"] = None
        frame["timestamp_utc"] = None

        channels = {}
        for name in [column for column in frame if column.startswith("feature_")]:
            channels[name] = ChannelSpec(
                channel_id=name,
                canonical_name=name,
                source_name=name,
                quantity="aggregated_sensor_feature",
                unit="source_reported",
                role="feature",
                is_model_feature=True,
                source_dataset="uci270",
                source_kind="laboratory",
            )
        channels["target_or_context"] = ChannelSpec(
            channel_id="target_or_context",
            canonical_name="target_or_context",
            source_name="target_or_context",
            quantity="gas_class_or_context",
            unit="category",
            role="target",
            is_model_feature=False,
            source_dataset="uci270",
            source_kind="laboratory",
        )
        manifest = DatasetManifest(
            dataset_id="uci270",
            version=str(config.get("version", "uci-repository-snapshot")),
            adapter="uci270",
            source_files=raw["source_files"],
            license="UCI page: research-only; no commercial use",
            use_restrictions=["research-only", "no commercial use"],
        )
        return DatasetBundle(observations=frame, manifest=manifest, channels=channels)

    def validate(self, bundle: DatasetBundle, config: dict[str, Any]) -> dict[str, Any]:
        report = validate_bundle(bundle)
        feature_columns = [name for name in bundle.channels if name.startswith("feature_")]
        if len(feature_columns) != 128:
            report["errors"].append(
                f"UCI270 requires 128 aggregated features; found {len(feature_columns)}"
            )
        if bundle.observations["timestamp_utc"].notna().any():
            report["errors"].append("UCI270 must not fabricate timestamps")
        return report
