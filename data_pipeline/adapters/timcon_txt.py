from __future__ import annotations

import re
from collections import OrderedDict
from pathlib import Path
from typing import Any

import pandas as pd

from data_pipeline.adapters.base import DatasetAdapter
from data_pipeline.contracts import ChannelSpec, DatasetBundle, DatasetManifest
from data_pipeline.provenance import inventory_files
from data_pipeline.validation import validate_bundle


class TIMCONTXTAdapter(DatasetAdapter):
    dataset_id = "timcon_txt"

    def inspect(self, source: Path, config: dict[str, Any]) -> dict[str, Any]:
        files = [source] if source.is_file() else sorted(source.glob("*.txt"))
        if not files:
            raise FileNotFoundError(f"No TIMCON TXT files found at {source}")
        return {"files": inventory_files(files), "format": "TIMCON raw log"}

    def load(self, source: Path, config: dict[str, Any]) -> dict[str, pd.DataFrame]:
        files = [source] if source.is_file() else sorted(source.glob("*.txt"))
        if not files:
            raise FileNotFoundError(f"No TIMCON TXT files found at {source}")

        records: list[dict[str, Any]] = []
        for path in files:
            current: dict[str, Any] | None = None
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                timestamp_match = re.search(
                    r'"(\d{1,2}\.\d{1,2}\.\d{4}\s+\d{1,2}:\d{2}:\d{2})"',
                    line,
                )
                if not timestamp_match:
                    continue
                timestamp = pd.to_datetime(
                    timestamp_match.group(1),
                    format="%d.%m.%Y %H:%M:%S",
                    errors="coerce",
                )
                if pd.isna(timestamp):
                    continue
                if current is None or current["timestamp_utc"] != timestamp:
                    current = {
                        "timestamp_utc": timestamp.tz_localize("UTC"),
                        "temperature": None,
                        "humidity": None,
                        "pressure": None,
                        "gas_sensor_reading": None,
                        "relay_temperature": None,
                        "__source_file": path.name,
                    }
                    records.append(current)

                patterns = {
                    "temperature": r"temp:\s*([\d.]+)\s*oC",
                    "humidity": r"hum:\s*([\d.]+)\s*%",
                    "pressure": r"pres:\s*([\d.]+)\s*mm",
                    "gas_sensor_reading": r"GAZ Mehtan:\s*([\d.]+)\s*ppm",
                    "relay_temperature": r"Temp Rele\d+:\s*([\d.]+)\s*oC",
                }
                for name, pattern in patterns.items():
                    match = re.search(pattern, line)
                    if match:
                        current[name] = float(match.group(1))

        if not records:
            raise ValueError(f"No timestamped TIMCON records found at {source}")
        frame = pd.DataFrame(records)
        frame["dataset_id"] = "timcon"
        frame["instance_id"] = frame["__source_file"].str.replace(".txt", "", regex=False)
        frame["entity_id"] = "timcon"
        frame["source_kind"] = "real"
        frame["sample_index"] = range(len(frame))
        return {
            "observations": frame,
            "labels": pd.DataFrame(),
            "source_files": inventory_files(files),
        }

    def normalize(self, raw: Any, config: dict[str, Any]) -> DatasetBundle:
        frame = raw["observations"].copy()
        channels = {
            name: ChannelSpec(
                channel_id=name,
                canonical_name=name,
                source_name=name,
                quantity="temperature" if "temperature" in name or name == "relay_temperature" else name,
                unit="degC" if "temperature" in name or name == "relay_temperature" else "unknown",
                role="feature",
                is_model_feature=True,
                source_dataset="timcon",
                source_kind="real",
            )
            for name in (
                "temperature",
                "humidity",
                "pressure",
                "relay_temperature",
                "gas_sensor_reading",
            )
            if name in frame.columns
        }
        manifest = DatasetManifest(
            dataset_id="timcon",
            version=str(config.get("version", "raw_txt_snapshot")),
            adapter="timcon_txt",
            source_files=raw.get("source_files", []),
        )
        return DatasetBundle(
            observations=frame,
            manifest=manifest,
            channels=channels,
        )

    def validate(self, bundle: DatasetBundle, config: dict[str, Any]) -> dict[str, Any]:
        return validate_bundle(bundle)
