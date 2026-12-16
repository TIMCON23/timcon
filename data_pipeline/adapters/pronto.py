from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from data_pipeline.adapters.base import DatasetAdapter
from data_pipeline.contracts import ChannelSpec, DatasetBundle, DatasetManifest
from data_pipeline.provenance import inventory_files
from data_pipeline.validation import validate_bundle


class PRONTOAdapter(DatasetAdapter):
    dataset_id = "pronto"

    def inspect(self, source: Path, config: dict[str, Any]) -> dict[str, Any]:
        files = sorted(path for path in source.rglob("*") if path.is_file())
        if not files:
            raise FileNotFoundError(f"No PRONTO files found at {source}")
        inventory = inventory_files(files)
        return {
            "files": inventory,
            "streams": {
                "process": [str(path) for path in files if "process" in path.name.lower()],
                "ultrasonic": [str(path) for path in files if "ultra" in path.name.lower()],
                "pressure": [str(path) for path in files if "pressure" in path.name.lower()],
                "events": [
                    str(path) for path in files
                    if any(token in path.name.lower() for token in ("alarm", "event", "operation", "log"))
                ],
                "video": [str(path) for path in files if path.suffix.lower() in (".mp4", ".avi", ".mov")],
            },
        }

    def load(self, source: Path, config: dict[str, Any]) -> dict[str, Any]:
        files = sorted(path for path in source.rglob("*") if path.is_file())
        if not files:
            raise FileNotFoundError(f"No PRONTO files found at {source}")

        process_frames = []
        event_frames = []
        high_frequency_frames = []

        for path in files:
            name = path.name.lower()
            if path.suffix.lower() not in (".csv", ".txt"):
                continue
            frame = pd.read_csv(path, sep=None, engine="python")
            if any(token in name for token in ("alarm", "event", "operation", "log")):
                frame["__source_file"] = path.name
                event_frames.append(frame)
            elif "pressure" in name or "ultra" in name:
                numeric = frame.select_dtypes(include="number")
                if numeric.empty:
                    continue
                aggregate = pd.DataFrame([{
                    "clip_source": path.name,
                    "mean": float(numeric.to_numpy().mean()),
                    "std": float(numeric.to_numpy().std(ddof=1)) if numeric.size > 1 else 0.0,
                    "median": float(np.nanmedian(numeric.to_numpy())),
                    "q25": float(np.nanquantile(numeric.to_numpy(), 0.25)),
                    "q75": float(np.nanquantile(numeric.to_numpy(), 0.75)),
                    "rms": float(np.sqrt(np.nanmean(np.square(numeric.to_numpy())))),
                    "peak_to_peak": float(np.nanmax(numeric.to_numpy()) - np.nanmin(numeric.to_numpy())),
                    "native_frequency_hz": config.get(
                        "native_frequency_hz",
                        5000.0 if "pressure" in name else 10000.0,
                    ),
                    "source_duration_s": 60.0,
                }])
                high_frequency_frames.append(aggregate)
            else:
                frame["__source_file"] = path.name
                process_frames.append(frame)

        return {
            "process": pd.concat(process_frames, ignore_index=True) if process_frames else pd.DataFrame(),
            "events": pd.concat(event_frames, ignore_index=True) if event_frames else pd.DataFrame(),
            "high_frequency": (
                pd.concat(high_frequency_frames, ignore_index=True)
                if high_frequency_frames else pd.DataFrame()
            ),
            "source_files": inventory_files(files),
        }

    def normalize(self, raw: Any, config: dict[str, Any]) -> DatasetBundle:
        process = raw["process"].copy()
        if process.empty:
            raise ValueError("PRONTO process 1-Hz table is required")

        time_column = next(
            (
                name for name in process.columns
                if name.lower() in ("timestamp", "timestamp_utc", "time", "datetime")
            ),
            None,
        )
        if time_column:
            process["timestamp_utc"] = pd.to_datetime(
                process[time_column],
                utc=True,
                errors="coerce",
            )
        process["dataset_id"] = "pronto"
        process["instance_id"] = process.get("__source_file", "pronto_run")
        process["entity_id"] = process.get("scenario_id", process["instance_id"])
        process["source_kind"] = "laboratory"
        process["sample_index"] = process.groupby("instance_id").cumcount()

        numeric_names = [
            name for name in process.select_dtypes(include="number").columns
            if name not in ("sample_index",)
        ]
        channels = {
            name: ChannelSpec(
                channel_id=name,
                canonical_name=name,
                source_name=name,
                quantity="process_variable",
                unit="unknown",
                role="feature",
                is_model_feature=True,
                source_dataset="pronto",
                source_kind="laboratory",
            )
            for name in numeric_names
        }

        events = raw["events"].copy()
        labels = events if not events.empty else None
        manifest = DatasetManifest(
            dataset_id="pronto",
            version=str(config.get("version", "snapshot")),
            adapter="pronto",
            source_files=raw["source_files"],
            license="CC-BY",
            native_frequency_hz=1.0,
            extra={
                "high_frequency_streams": raw["high_frequency"].to_dict(orient="records"),
                "video_included": False,
            },
        )
        return DatasetBundle(
            observations=process,
            labels=labels,
            manifest=manifest,
            channels=channels,
        )

    def validate(self, bundle: DatasetBundle, config: dict[str, Any]) -> dict[str, Any]:
        report = validate_bundle(bundle)
        if "timestamp_utc" not in bundle.observations:
            report["errors"].append("PRONTO process stream requires a timestamp column")
        return report
