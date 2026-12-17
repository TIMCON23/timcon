from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Обчислює SHA-256 хеш вхідного файлу для відтворюваності інвентаризації."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inventory_files(paths: Iterable[Path]) -> list[dict[str, object]]:
    """Формує детермінований перелік файлів із розміром і SHA-256."""
    inventory: list[dict[str, object]] = []
    for path in sorted((Path(item) for item in paths), key=lambda item: str(item)):
        if not path.is_file():
            continue
        inventory.append({
            "path": str(path.as_posix()),
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        })
    return inventory


def build_origin_record(
    *,
    data_origin: str,
    native_frequency_hz: float | None = None,
    effective_frequency_hz: float | None = None,
    reconstruction_method: str | None = None,
    notes: str | None = None,
) -> dict[str, object]:
    """
    Формує паспорт походження потоку даних (Крок 1).
    Дозволяє явно відрізняти реальні сенсорні вимірювання ('real'),
    реконструйовані/інтерпольовані ряди ('reconstructed') та синтетику ('synthetic').
    """
    allowed = {"real", "reconstructed", "synthetic"}
    if data_origin not in allowed:
        raise ValueError(
            f"Unsupported data_origin '{data_origin}'. Expected one of {sorted(allowed)}"
        )
    return {
        "data_origin": data_origin,
        "native_frequency_hz": native_frequency_hz,
        "effective_frequency_hz": effective_frequency_hz,
        "is_reconstructed": data_origin == "reconstructed",
        "reconstruction_method": reconstruction_method,
        "notes": notes,
    }


def canonical_json(value: object) -> str:
    """Серіалізує об'єкт у канонічний JSON для стабільного хешування й архівування."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))