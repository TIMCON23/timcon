from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from data_pipeline.adapters.base import DatasetAdapter
from data_pipeline.contracts import ChannelSpec, DatasetBundle, DatasetManifest
from data_pipeline.provenance import build_origin_record, inventory_files
from data_pipeline.validation import validate_bundle


class PRONTOAdapter(DatasetAdapter):
    """Адаптер датасету PRONTO з фіксацією походження та частоти потоків."""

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

        process_frames: list[pd.DataFrame] = []
        event_frames: list[pd.DataFrame] = []
        high_frequency_frames: list[pd.DataFrame] = []
        default_duration_s = float(config.get("source_duration_s", 60.0))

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
                values = numeric.to_numpy(dtype=np.float64)
                # Зберігаємо окрему частоту для HF-потоків, щоб не підміняти нею 1-Гц маніфест.
                native_hz = float(
                    config.get(
                        "hf_frequency_hz",
                        5000.0 if "pressure" in name else 10000.0,
                    )
                )
                aggregate = pd.DataFrame([{
                    "clip_source": path.name,
                    "stream_kind": "pressure" if "pressure" in name else "ultrasonic",
                    "sample_count": int(values.size),
                    "mean": float(np.nanmean(values)),
                    "std": float(np.nanstd(values, ddof=1)) if values.size > 1 else 0.0,
                    "median": float(np.nanmedian(values)),
                    "q25": float(np.nanquantile(values, 0.25)),
                    "q75": float(np.nanquantile(values, 0.75)),
                    "rms": float(np.sqrt(np.nanmean(np.square(values)))),
                    "peak_to_peak": float(np.nanmax(values) - np.nanmin(values)),
                    "native_frequency_hz": native_hz,
                    "source_duration_s": default_duration_s,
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

        data_origin = str(config.get("data_origin", "real"))
        source_kind = str(config.get("source_kind", "laboratory"))
        process_hz = float(config.get("process_frequency_hz", 1.0))

        process["dataset_id"] = "pronto"
        process["instance_id"] = process["__source_file"] if "__source_file" in process else "pronto_run"
        # Безпечний fallback для entity_id, якщо scenario_id відсутній або містить NaN.
        if "scenario_id" in process:
            process["entity_id"] = process["scenario_id"].fillna(process["instance_id"])
        else:
            process["entity_id"] = process["instance_id"]
        process["source_kind"] = source_kind
        process["data_origin"] = data_origin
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
                source_kind=source_kind,
            )
            for name in numeric_names
        }

        events = raw["events"].copy()
        labels = events if not events.empty else None
        hf_df: pd.DataFrame = raw["high_frequency"]
        hf_records = hf_df.to_dict(orient="records") if not hf_df.empty else []

        origin_records = [
            build_origin_record(
                data_origin=data_origin,
                native_frequency_hz=process_hz,
                effective_frequency_hz=process_hz,
                reconstruction_method=config.get("reconstruction_method"),
                notes="PRONTO process stream",
            )
        ]
        for rec in hf_records:
            origin_records.append(
                build_origin_record(
                    data_origin=data_origin,
                    native_frequency_hz=rec.get("native_frequency_hz"),
                    effective_frequency_hz=None,
                    reconstruction_method="window_aggregate_summary",
                    notes=f"HF stream summary: {rec.get('clip_source')}",
                )
            )

        manifest = DatasetManifest(
            dataset_id="pronto",
            version=str(config.get("version", "snapshot")),
            adapter="pronto",
            source_files=raw["source_files"],
            license="CC-BY",
            source_kind_policy=source_kind,
            native_frequency_hz=process_hz,
            origin_records=origin_records,
            extra={
                "data_origin": data_origin,
                "high_frequency_streams": hf_records,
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
        else:
            parsed_ts = pd.to_datetime(bundle.observations["timestamp_utc"], utc=True, errors="coerce")
            if parsed_ts.isna().any():
                report["errors"].append("PRONTO process stream contains unparseable timestamps")
        report["errors"] = list(dict.fromkeys(report["errors"]))
        # Гарантуємо, що помилки специфічні для PRONTO потрапляють і в bundle.quality_report.
        if bundle.quality_report is not None:
            bundle.quality_report.errors = list(report["errors"])
        return report