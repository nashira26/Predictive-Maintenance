"""Loads the saved model and its metadata, and turns one request into a probability."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from app.schemas import PredictRequest
from pm.features import add_engineered, make_X


class ModelService:
    def __init__(self, model, metadata: dict):
        self.model = model
        self.metadata = metadata
        self.version: str = metadata["model_version"]
        self.threshold: float = float(metadata["threshold"])
        self.engineered: bool = metadata["features"] == "engineered"
        self.ranges: dict[str, list[float]] = metadata.get("training_ranges", {})

    @classmethod
    def load(cls, model_dir: str | Path) -> "ModelService":
        model_dir = Path(model_dir)
        model = joblib.load(model_dir / "model.joblib")
        metadata = json.loads((model_dir / "metadata.json").read_text())
        return cls(model, metadata)

    def _frame(self, req: PredictRequest) -> pd.DataFrame:
        return pd.DataFrame([req.model_dump()])

    def out_of_range(self, req: PredictRequest) -> list[str]:
        row = add_engineered(self._frame(req)).iloc[0]
        flagged = []
        for col, (lo, hi) in self.ranges.items():
            if col in row and not (lo <= row[col] <= hi):
                flagged.append(col)
        return flagged

    def predict_proba(self, req: PredictRequest) -> float:
        X = make_X(self._frame(req), self.engineered)
        return float(self.model.predict_proba(X)[0, 1])
