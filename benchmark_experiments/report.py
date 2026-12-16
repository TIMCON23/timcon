from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def write_report(path: Path, manifest: dict[str, Any], metrics: dict[str, Any]) -> None:
    lines = [
        "# TIMCON experiment report",
        "",
        f"- Experiment: `{manifest['experiment_id']}`",
        f"- Dataset: `{manifest['dataset']['id']}`",
        f"- Commit: `{manifest['commit_sha'] or 'unknown'}`",
        "",
        "## Metrics",
        "",
    ]
    for name, value in metrics.items():
        lines.append(f"- `{name}`: `{value}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
