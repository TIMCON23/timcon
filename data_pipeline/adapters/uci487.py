from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from data_pipeline.adapters.base import DatasetAdapter
from data_pipeline.contracts import ChannelSpec, DatasetBundle, DatasetManifest
from data_pipeline.provenance import inventory_files
from data_pipeline.validation import validate_bundle


class UCI487Adapter(DatasetAdapter):
    dataset_id = "uci487"

    def inspect(self, source: Path, config: dict[str, Any]) -> dict[str, Any]:
        files = [source] if source.is_file() else sorted(source.rglob("*.[tT][xX][tT]"))
        if not files:
            raise FileNotFoundError(f"No UCI487 text files found at {source}")
        schemas = []
        for path in files:
            frame = pd.read_csv(path, sep=r"\s+", header=None, nrows=20)
            schemas.append({
                "path": str(path),
                "column_count": len(frame.columns),
            })
        return {"files": inventory_files(files), "schemas": schemas}

    def load(self, source: Path, config: dict[str, Any]) -> dict[str, Any]:
        files = [source] if source.is_file() else sorted(source.rglob("*.[tT][xX][tT]"))
        if not files:
            raise FileNotFoundError(f"No UCI487 text files found at {source}")
        frames = []
        chunk_rows = int(config.get("chunk_rows", 250000))
        for path in files:
            reader = pd.read_csv(
                path,
                sep=r"\s+",
                header=None,
                chunksize=chunk_rows,
            )
            for chunk in reader:
                if len(chunk.columns) != 20:
                    raise ValueError(
                        f"{path.name} has {len(chunk.columns)} columns; UCI487 requires 20"
                    )
                chunk["__instance_id"] = path.stem
                frames.append(chunk)
        return {
            "observations": pd.concat(frames, ignore_index=True),
            "source_files": inventory_files(files),
        }

    def normalize(self, raw: Any, config: dict[str, Any]) -> DatasetBundle:
        frame = raw["observations"].copy()
        names = [
            "relative_time_s",
            "co_concentration",
            "humidity",
            "temperature",
            "flow_rate",
            "heater_voltage",
            *[f"R{index}" for index in range(1, 15)],
            "__instance_id",
        ]
        frame.columns = names
        frame["dataset_id"] = "uci487"
        frame["instance_id"] = frame["__instance_id"]
        frame["entity_id"] = "gas_sensor_array"
        frame["source_kind"] = "laboratory"
        frame["sample_index"] = frame.groupby("__instance_id").cumcount()

        channels = {}
        for name in [f"R{index}" for index in range(1, 15)]:
            channels[name] = ChannelSpec(
                channel_id=name,
                canonical_name=name,
                source_name=name,
                quantity="gas_sensor_resistance",
                unit="Mohm",
                role="feature",
                is_model_feature=True,
                source_dataset="uci487",
                source_kind="laboratory",
            )
        for name in ("co_concentration", "humidity", "temperature", "flow_rate", "heater_voltage"):
            channels[name] = ChannelSpec(
                channel_id=name,
                canonical_name=name,
                source_name=name,
                quantity=name,
                unit="unknown",
                role="target" if name == "co_concentration" else "context",
                is_model_feature=name != "co_concentration",
                source_dataset="uci487",
                source_kind="laboratory",
            )

        manifest = DatasetManifest(
            dataset_id="uci487",
            version=str(config.get("version", "uci-repository-snapshot")),
            adapter="uci487",
            source_files=raw["source_files"],
            license="UCI page: CC BY 4.0",
            native_frequency_hz=3.5,
        )
        return DatasetBundle(observations=frame, manifest=manifest, channels=channels)

    def validate(self, bundle: DatasetBundle, config: dict[str, Any]) -> dict[str, Any]:
        report = validate_bundle(bundle)
        sensor_columns = [name for name in bundle.channels if name.startswith("R")]
        if len(sensor_columns) != 14:
            report["errors"].append("UCI487 requires 14 sensor channels")
        if "co_concentration" in bundle.model_feature_names():
            report["errors"].append("CO concentration must not enter unsupervised X")
        return report

