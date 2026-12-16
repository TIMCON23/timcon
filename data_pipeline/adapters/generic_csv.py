from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from data_pipeline.adapters.base import DatasetAdapter
from data_pipeline.contracts import ChannelSpec, DatasetBundle, DatasetManifest
from data_pipeline.provenance import inventory_files
from data_pipeline.validation import validate_bundle


class GenericCSVAdapter(DatasetAdapter):
    dataset_id = "generic_csv"

    def inspect(self, source: Path, config: dict[str, Any]) -> dict[str, Any]:
        files = [source] if source.is_file() else sorted(source.glob("*.csv"))
        if not files:
            raise FileNotFoundError(f"No CSV files found at {source}")
        return {
            "files": inventory_files(files),
            "schemas": [
                {
                    "path": str(path),
                    "columns": pd.read_csv(path, nrows=20).columns.tolist(),
                }
                for path in files
            ],
        }

    def load(self, source: Path, config: dict[str, Any]) -> dict[str, pd.DataFrame]:
        files = [source] if source.is_file() else sorted(source.glob("*.csv"))
        if not files:
            raise FileNotFoundError(f"No CSV files found at {source}")
        mapping = config.get("columns", {})
        frames = []
        for file_index, path in enumerate(files):
            frame = pd.read_csv(path)
            instance_column = mapping.get("instance_column")
            if not instance_column or instance_column not in frame:
                frame["instance_id"] = f"file_{file_index}"
            frames.append(frame)
        return {
            "observations": pd.concat(frames, ignore_index=True),
            "labels": pd.DataFrame(),
            "source_files": inventory_files(files),
        }

    def normalize(self, raw: Any, config: dict[str, Any]) -> DatasetBundle:
        frame = raw["observations"].copy()
        mapping = config.get("columns", {})
        timestamp_column = mapping.get("timestamp")
        if timestamp_column and timestamp_column in frame:
            frame["timestamp_utc"] = pd.to_datetime(
                frame[timestamp_column],
                utc=True,
                errors="coerce",
            )
        frame["dataset_id"] = config.get("dataset_id", "generic_csv")
        frame["source_kind"] = config.get("source_kind", "unknown")
        if "sample_index" not in frame:
            frame["sample_index"] = range(len(frame))
        if "entity_id" not in frame:
            frame["entity_id"] = frame["instance_id"]

        feature_names = mapping.get("features", [])
        channels = {
            name: ChannelSpec(
                channel_id=name,
                canonical_name=name,
                source_name=name,
                quantity="unknown",
                unit="unknown",
                role="feature",
                is_model_feature=True,
                source_dataset=config.get("dataset_id", "generic_csv"),
            )
            for name in feature_names
            if name in frame.columns
        }
        label_names = set(mapping.get("labels", []))
        labels = frame[[name for name in label_names if name in frame]].copy()
        manifest = DatasetManifest(
            dataset_id=config.get("dataset_id", "generic_csv"),
            version=str(config.get("version", "snapshot")),
            adapter="generic_csv",
            source_files=raw.get("source_files", []),
            license=config.get("license"),
            use_restrictions=config.get("use_restrictions", []),
        )
        return DatasetBundle(
            observations=frame,
            labels=labels if not labels.empty else None,
            manifest=manifest,
            channels=channels,
        )

    def validate(self, bundle: DatasetBundle, config: dict[str, Any]) -> dict[str, Any]:
        return validate_bundle(bundle)
