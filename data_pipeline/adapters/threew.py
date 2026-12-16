from __future__ import annotations

from configparser import ConfigParser
from pathlib import Path
from typing import Any

import pandas as pd

from data_pipeline.adapters.base import DatasetAdapter
from data_pipeline.contracts import ChannelSpec, DatasetBundle, DatasetManifest
from data_pipeline.provenance import inventory_files
from data_pipeline.validation import validate_bundle


class ThreeWAdapter(DatasetAdapter):
    dataset_id = "threew_v2"

    def inspect(self, source: Path, config: dict[str, Any]) -> dict[str, Any]:
        files = sorted(source.rglob("*.parquet"))
        ini_files = sorted(source.rglob("dataset.ini"))
        if not files:
            raise FileNotFoundError(f"No 3W Parquet files found at {source}")
        schemas = []
        for path in files[:20]:
            frame = pd.read_parquet(path).head(20)
            schemas.append({"path": str(path), "columns": frame.columns.tolist()})
        return {
            "files": inventory_files(files),
            "dataset_ini": [str(path) for path in ini_files],
            "schemas": schemas,
        }

    def load(self, source: Path, config: dict[str, Any]) -> dict[str, Any]:
        files = sorted(source.rglob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"No 3W Parquet files found at {source}")

        ini_path = next(iter(sorted(source.rglob("dataset.ini"))), None)
        dataset_ini: dict[str, Any] = {}
        if ini_path:
            parser = ConfigParser()
            parser.read(ini_path)
            dataset_ini = {
                section: dict(parser.items(section))
                for section in parser.sections()
            }

        frames = []
        for path in files:
            frame = pd.read_parquet(path)
            frame["__source_file"] = path.name
            frame["__source_kind"] = self._infer_source_kind(path)
            frame["__instance_id"] = path.stem
            frame["__entity_id"] = frame.get("well_id", pd.Series([path.stem] * len(frame)))
            frames.append(frame)
        return {
            "observations": pd.concat(frames, ignore_index=True),
            "dataset_ini": dataset_ini,
            "source_files": inventory_files(files),
        }

    @staticmethod
    def _infer_source_kind(path: Path) -> str:
        parts = [part.lower() for part in path.parts]
        if any("real" in part for part in parts):
            return "real"
        if any("sim" in part for part in parts):
            return "simulated"
        if any("hand" in part or "drawn" in part for part in parts):
            return "hand_drawn"
        return "unknown"

    def normalize(self, raw: Any, config: dict[str, Any]) -> DatasetBundle:
        frame = raw["observations"].copy()
        frame["dataset_id"] = "threew_v2"
        frame["instance_id"] = frame["__instance_id"]
        frame["entity_id"] = frame["__entity_id"].astype(str)
        frame["source_kind"] = frame["__source_kind"]
        frame["sample_index"] = range(len(frame))

        if "timestamp" in frame:
            frame["timestamp_utc"] = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
        elif isinstance(frame.index, pd.DatetimeIndex):
            frame["timestamp_utc"] = pd.to_datetime(frame.index, utc=True)

        label_columns = [
            name for name in ("class", "state", "label_class", "label_state")
            if name in frame.columns
        ]
        labels = frame[["dataset_id", "instance_id", "source_kind", "sample_index"] + label_columns].copy()
        if "class" in labels:
            labels.rename(columns={"class": "label_class"}, inplace=True)
        if "state" in labels:
            labels.rename(columns={"state": "label_state"}, inplace=True)

        excluded = set(label_columns + [
            "dataset_id", "instance_id", "entity_id", "source_kind", "sample_index",
            "timestamp_utc", "timestamp", "__source_file", "__source_kind",
            "__instance_id", "__entity_id", "well_id",
        ])
        channels = {}
        for name in frame.select_dtypes(include="number").columns:
            if name not in excluded:
                channels[name] = ChannelSpec(
                    channel_id=name,
                    canonical_name=name,
                    source_name=name,
                    quantity="unknown",
                    unit="unknown",
                    role="feature",
                    is_model_feature=True,
                    source_dataset="threew_v2",
                )

        manifest = DatasetManifest(
            dataset_id="threew_v2",
            version=str(config.get("version", "2.0.0")),
            adapter="threew",
            source_files=raw["source_files"],
            license=config.get("license", "CC-BY-4.0"),
            source_kind_policy="infer_from_path_else_unknown",
            native_frequency_hz=1.0,
        )
        return DatasetBundle(
            observations=frame,
            labels=labels,
            manifest=manifest,
            channels=channels,
        )

    def validate(self, bundle: DatasetBundle, config: dict[str, Any]) -> dict[str, Any]:
        report = validate_bundle(bundle)
        if bundle.labels is not None:
            overlap = set(bundle.model_feature_names()).intersection(
                set(bundle.labels.columns)
            )
            if overlap:
                report["errors"].append(
                    "3W label columns are model features: " + ", ".join(sorted(overlap))
                )
        return report

