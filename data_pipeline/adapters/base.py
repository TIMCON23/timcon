from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class DatasetAdapter(ABC):
    dataset_id: str

    @abstractmethod
    def inspect(self, source: Path, config: dict[str, Any]) -> dict[str, Any]:
        """Return file inventory and lightweight source metadata."""

    @abstractmethod
    def load(self, source: Path, config: dict[str, Any]) -> Any:
        """Load source files without changing labels or source values."""

    @abstractmethod
    def normalize(self, raw: Any, config: dict[str, Any]) -> Any:
        """Return a DatasetBundle in canonical schema."""

    @abstractmethod
    def validate(self, bundle: Any, config: dict[str, Any]) -> dict[str, Any]:
        """Validate a bundle and return a report."""

