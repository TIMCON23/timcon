from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from data_pipeline.contracts import DatasetBundle


def export_bundle(bundle: DatasetBundle, out: Path) -> dict[str, str]:
    out.mkdir(parents=True, exist_ok=True)
    observations_path = out / "observations.parquet"
    bundle.observations.to_parquet(observations_path, index=False)
    if bundle.labels is not None:
        labels_path = out / "labels.parquet"
        bundle.labels.to_parquet(labels_path, index=False)
    else:
        labels_path = None

    manifest_path = out / "dataset_manifest.json"
    manifest_path.write_text(
        json.dumps(bundle.manifest.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    quality_path = out / "quality_report.json"
    quality_path.write_text(
        json.dumps(
            bundle.quality_report.to_dict() if bundle.quality_report else {},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    channels_path = out / "channels.json"
    channels_path.write_text(
        json.dumps(
            {
                name: {
                    key: value
                    for key, value in spec.__dict__.items()
                    if value is not None
                }
                for name, spec in bundle.channels.items()
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    result = {
        "observations": str(observations_path),
        "manifest": str(manifest_path),
        "quality_report": str(quality_path),
        "channels": str(channels_path),
    }
    if labels_path is not None:
        result["labels"] = str(labels_path)
    return result

