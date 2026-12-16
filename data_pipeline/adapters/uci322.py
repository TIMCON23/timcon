from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from data_pipeline.adapters.base import DatasetAdapter
from data_pipeline.contracts import ChannelSpec, DatasetBundle, DatasetManifest
from data_pipeline.provenance import inventory_files
from data_pipeline.validation import validate_bundle


class UCI322Adapter(DatasetAdapter):
    dataset_id = "uci322"

    def inspect(self, source: Path, config: dict[str, Any]) -> dict[str, Any]:
        files = [source] if source.is_file() else sorted(source.rglob("*.[tT][xX][tT]"))
        if not files:
            raise FileNotFoundError(f"No UCI322 text files found at {source}")
        schemas = []
        for path in files:
            frame = pd.read_csv(path, sep=r"\s+", header=None, nrows=20)
            schemas.append({
                "path": str(path),
                "column_count": len(frame.columns),
                "shape_preview": list(frame.shape),
            })
        return {"files": inventory_files(files), "schemas": schemas}

    def load(self, source: Path, config: dict[str, Any]) -> dict[str, Any]:
        files = [source] if source.is_file() else sorted(source.rglob("*.[tT][xX][tT]"))
        if not files:
            raise FileNotFoundError(f"No UCI322 text files found at {source}")
        chunks = []
        chunk_rows = int(config.get("chunk_rows", 250000))
        for path in files:
            reader = pd.read_csv(
                path,
                sep=r"\s+",
                header=None,
                chunksize=chunk_rows,
            )
            for chunk in reader:
                if len(chunk.columns) != 19:
                    raise ValueError(
                        f"{path.name} has {len(chunk.columns)} columns; UCI322 requires 19"
                    )
                chunk["__instance_id"] = path.stem
                chunks.append(chunk)
        return {
            "observations": pd.concat(chunks, ignore_index=True),
            "source_files": inventory_files(files),
        }

    def normalize(self, raw: Any, config: dict[str, Any]) -> DatasetBundle:
        frame = raw["observations"].copy()
        frame.columns = [
            "relative_time_s",
            "gas_concentration_1_ppm",
            "ethylene_concentration_ppm",
            *[f"sensor_{index:02d}" for index in range(1, 17)],
            "__instance_id",
        ]
        frame["dataset_id"] = "uci322"
        frame["instance_id"] = frame["__instance_id"]
        frame["entity_id"] = "gas_sensor_array"
        frame["source_kind"] = "laboratory"
        frame["sample_index"] = frame.groupby("__instance_id").cumcount()

        channels = {}
        for name in [f"sensor_{index:02d}" for index in range(1, 17)]:
            channels[name] = ChannelSpec(
                channel_id=name,
                canonical_name=name,
                source_name=name,
                quantity="gas_sensor_response",
                unit="source_reported",
                role="feature",
                is_model_feature=True,
                source_dataset="uci322",
                source_kind="laboratory",
            )
        for name in ("gas_concentration_1_ppm", "ethylene_concentration_ppm"):
            channels[name] = ChannelSpec(
                channel_id=name,
                canonical_name=name,
                source_name=name,
                quantity="gas_concentration",
                unit="ppm",
                role="target",
                is_model_feature=False,
                source_dataset="uci322",
                source_kind="laboratory",
            )

        manifest = DatasetManifest(
            dataset_id="uci322",
            version=str(config.get("version", "uci-repository-snapshot")),
            adapter="uci322",
            source_files=raw["source_files"],
            license="UCI page: research-only; no commercial use",
            use_restrictions=["research-only", "no commercial use"],
            native_frequency_hz=100.0,
        )
        return DatasetBundle(observations=frame, manifest=manifest, channels=channels)

    def validate(self, bundle: DatasetBundle, config: dict[str, Any]) -> dict[str, Any]:
        report = validate_bundle(bundle)
        sensor_columns = [
            name for name in bundle.channels
            if name.startswith("sensor_")
        ]
        if len(sensor_columns) != 16:
            report["errors"].append("UCI322 requires 16 sensor channels")
        return report
