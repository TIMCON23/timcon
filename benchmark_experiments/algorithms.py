from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


class AnomalyModel(ABC):
    @abstractmethod
    def fit(self, X_train: pd.DataFrame, *, metadata: dict[str, Any] | None = None) -> "AnomalyModel":
        ...

    @abstractmethod
    def score_samples(self, X: pd.DataFrame) -> np.ndarray:
        ...

    @abstractmethod
    def predict(self, X: pd.DataFrame, threshold: float | None = None) -> np.ndarray:
        ...

    @abstractmethod
    def save(self, path: Path) -> None:
        ...

    @classmethod
    @abstractmethod
    def load(cls, path: Path) -> "AnomalyModel":
        ...

    def align_features(self, frame: pd.DataFrame) -> pd.DataFrame:
        if not hasattr(self, "feature_names"):
            raise RuntimeError("Model has not been fitted")
        missing = set(self.feature_names).difference(frame.columns)
        extra = set(frame.columns).difference(self.feature_names)
        if missing:
            raise ValueError("Missing model features: " + ", ".join(sorted(missing)))
        if extra:
            # Metadata is allowed only by caller; never silently passes it to the model.
            pass
        return frame[self.feature_names]


class StaticThreeSigma(AnomalyModel):
    def fit(self, X_train: pd.DataFrame, *, metadata: dict[str, Any] | None = None) -> "StaticThreeSigma":
        self.feature_names = list(X_train.columns)
        values = X_train[self.feature_names].to_numpy(dtype=float)
        self.mean = np.nanmean(values, axis=0)
        self.std = np.nanstd(values, axis=0)
        self.std = np.where(self.std > 0, self.std, 1.0)
        self.metadata = metadata or {}
        return self

    def score_samples(self, X: pd.DataFrame) -> np.ndarray:
        aligned = self.align_features(X).to_numpy(dtype=float)
        z = np.abs((aligned - self.mean) / self.std)
        return np.nanmax(z, axis=1)

    def predict(self, X: pd.DataFrame, threshold: float | None = None) -> np.ndarray:
        k = 3.0 if threshold is None else threshold
        return (self.score_samples(X) > k).astype(int)

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "feature_names": self.feature_names,
            "mean": self.mean,
            "std": self.std,
            "metadata": self.metadata,
        }, path / "model.joblib")

    @classmethod
    def load(cls, path: Path) -> "StaticThreeSigma":
        payload = joblib.load(path / "model.joblib")
        model = cls()
        model.feature_names = payload["feature_names"]
        model.mean = payload["mean"]
        model.std = payload["std"]
        model.metadata = payload["metadata"]
        return model


class IsolationForestModel(AnomalyModel):
    def __init__(self, params: dict[str, Any] | None = None):
        self.params = params or {"n_estimators": 300, "contamination": "auto", "random_state": 42}

    def fit(self, X_train: pd.DataFrame, *, metadata: dict[str, Any] | None = None) -> "IsolationForestModel":
        self.feature_names = list(X_train.columns)
        self.model = IsolationForest(**self.params)
        self.model.fit(X_train[self.feature_names].to_numpy(dtype=float))
        self.metadata = metadata or {}
        return self

    def score_samples(self, X: pd.DataFrame) -> np.ndarray:
        return -self.model.score_samples(
            self.align_features(X).to_numpy(dtype=float)
        )

    def predict(self, X: pd.DataFrame, threshold: float | None = None) -> np.ndarray:
        scores = self.score_samples(X)
        if threshold is None:
            return (self.model.predict(
                self.align_features(X).to_numpy(dtype=float)
            ) == -1).astype(int)
        return (scores >= threshold).astype(int)

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "feature_names": self.feature_names,
            "model": self.model,
            "params": self.params,
            "metadata": self.metadata,
        }, path / "model.joblib")

    @classmethod
    def load(cls, path: Path) -> "IsolationForestModel":
        payload = joblib.load(path / "model.joblib")
        model = cls(payload["params"])
        model.feature_names = payload["feature_names"]
        model.model = payload["model"]
        model.metadata = payload["metadata"]
        return model
