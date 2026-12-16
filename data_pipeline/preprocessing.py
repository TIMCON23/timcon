from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, StandardScaler


@dataclass
class TrainOnlyPreprocessor:
    scaler_name: str = "robust"

    def fit(self, train: pd.DataFrame, feature_names: list[str]) -> "TrainOnlyPreprocessor":
        self.feature_names = list(feature_names)
        self.imputer = SimpleImputer(strategy="median")
        train_values = self.imputer.fit_transform(train[self.feature_names])
        if self.scaler_name == "standard":
            self.scaler = StandardScaler()
        else:
            self.scaler = RobustScaler()
        self.scaler.fit(train_values)
        self.fitted = True
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        if not getattr(self, "fitted", False):
            raise RuntimeError("Preprocessor must be fitted on train data")
        missing = set(self.feature_names).difference(frame.columns)
        if missing:
            raise KeyError("Missing features: " + ", ".join(sorted(missing)))
        values = self.imputer.transform(frame[self.feature_names])
        scaled = self.scaler.transform(values)
        return pd.DataFrame(scaled, index=frame.index, columns=self.feature_names)
