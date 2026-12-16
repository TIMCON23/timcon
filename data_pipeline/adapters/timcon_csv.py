from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from data_pipeline.adapters.base import DatasetAdapter
from data_pipeline.contracts import ChannelSpec, DatasetBundle, DatasetManifest
from data_pipeline.provenance import inventory_files
from data_pipeline.validation import validate_bundle


class TIMCONCSVAdapter(DatasetAdapter):
    dataset_id = "timcon_csv"

    def inspect(self, source: Path, config: dict[str, Any]) -> dict[str, Any]:
        files = [source] if source.is_file() else sorted(source.glob("*.[ct][so]v"))
        if not files:
            raise FileNotFoundError(f"No TIMCON CSV files found at {source}")
        schemas = []
        for path in files:
            frame = pd.read_csv(path, nrows=20)
            schemas.append({"path": str(path), "columns": frame.columns.tolist()})
        return {"files": inventory_files(files), "schemas": schemas}

    def load(self, source: Path, config: dict[str, Any]) -> dict[str, pd.DataFrame]:
        files = [source] if source.is_file() else sorted(source.glob("*.csv"))
        if not files:
            raise FileNotFoundError(f"No TIMCON CSV files found at {source}")
        frames = []
        for path in files:
            frame = pd.read_csv(path)
            frame["__source_file"] = path.name
            frames.append(frame)
        return {
            "observations": pd.concat(frames, ignore_index=True),
            "labels": pd.DataFrame(),
            "source_files": inventory_files(files),
        }

    def normalize(self, raw: Any, config: dict[str, Any]) -> DatasetBundle:
        frame = raw["observations"].copy()
        timestamp_column = "DateTime" if "DateTime" in frame else "timestamp"
        frame["timestamp_utc"] = pd.to_datetime(frame[timestamp_column], errors="coerce", utc=True)
        frame["dataset_id"] = "timcon"
        synthetic = frame["__source_file"].str.contains("attack", case=False, na=False)
        frame["source_kind"] = synthetic.map(
            lambda is_synthetic: "synthetic_injected" if is_synthetic else "real"
        )
        frame["instance_id"] = frame["__source_file"].str.replace(".csv", "", regex=False)
        frame["entity_id"] = "timcon"
        frame["sample_index"] = range(len(frame))

        rename = {
            "Temperature": "temperature",
            "Humidity": "humidity",
            "Pressure": "pressure",
            "Relay_Temperature": "relay_temperature",
            "CO2_ppm": "gas_sensor_reading",
        }
        frame.rename(columns=rename, inplace=True)

        channel_specs = {
            "temperature": ChannelSpec(
                "temperature", "temperature", "Temperature", "temperature",
                unit="degC", role="feature", is_model_feature=True,
                source_dataset="timcon", source_kind="real", semantic_verified=True,
            ),
            "humidity": ChannelSpec(
                "humidity", "relative_humidity", "Humidity", "relative_humidity",
                unit="percent", role="feature", is_model_feature=True,
                source_dataset="timcon", source_kind="real", semantic_verified=True,
            ),
            "pressure": ChannelSpec(
                "pressure", "barometric_pressure", "Pressure", "pressure",
                unit="source_reported", role="feature", is_model_feature=True,
                source_dataset="timcon", source_kind="real", semantic_verified=False,
            ),
            "relay_temperature": ChannelSpec(
                "relay_temperature", "relay_temperature", "Relay_Temperature",
                "temperature", unit="degC", role="feature", is_model_feature=True,
                source_dataset="timcon", source_kind="real", semantic_verified=True,
            ),
            "gas_sensor_reading": ChannelSpec(
                "gas_sensor_reading", "gas_sensor_reading", "CO2_ppm",
                "gas_sensor_response", unit="ppm_reported_by_source",
                role="feature", is_model_feature=True, analyte="unknown",
                source_dataset="timcon", source_kind="real", semantic_verified=False,
                notes="Legacy name is not proof of a CO2 or methane measurement.",
            ),
        }
        channels = {
            name: spec for name, spec in channel_specs.items() if name in frame.columns
        }
        manifest = DatasetManifest(
            dataset_id="timcon",
            version=str(config.get("version", "legacy_csv_snapshot")),
            adapter="timcon_csv",
            source_files=raw.get("source_files", []),
            license=config.get("license"),
        )
        return DatasetBundle(
            observations=frame,
            manifest=manifest,
            channels=channels,
        )

    def validate(self, bundle: DatasetBundle, config: dict[str, Any]) -> dict[str, Any]:
        report = validate_bundle(bundle)
        if "gas_sensor_reading" in bundle.observations:
            bundle.channels["gas_sensor_reading"].notes = (
                "GAZ Mehtan / legacy CO2_ppm remains unverified."
            )
        return report

