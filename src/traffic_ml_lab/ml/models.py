from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest

from traffic_ml_lab.schemas import PredictionResult, WindowFeatures

FEATURE_COLUMNS = [
    "requests_per_second",
    "error_rate",
    "p50_latency_ms",
    "p95_latency_ms",
    "p99_latency_ms",
    "unique_users",
    "unique_sessions",
    "bot_ratio",
    "endpoint_entropy",
    "status_5xx_count",
    "status_4xx_count",
]


def features_to_vector(features: WindowFeatures) -> np.ndarray:
    return np.array(
        [[getattr(features, col) for col in FEATURE_COLUMNS]], dtype=np.float64
    )


def features_to_dict(features: WindowFeatures) -> dict[str, float]:
    return {col: float(getattr(features, col)) for col in FEATURE_COLUMNS}


class AnomalyModel(ABC):
    name: str = "base"
    version: str = "0.0.0"

    @abstractmethod
    def predict(self, features: WindowFeatures) -> PredictionResult:
        ...

    def save(self, path: Path) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> AnomalyModel:
        return joblib.load(path)


class ZScoreModel(AnomalyModel):
    """Simple statistical baseline — great starting point for Lab 1."""

    name = "zscore_baseline"
    version = "1.0.0"

    def __init__(self, threshold: float = 3.0) -> None:
        self.threshold = threshold
        # Running stats (updated online in production; fixed here for demo)
        self._means = {
            "requests_per_second": 25.0,
            "error_rate": 0.02,
            "p95_latency_ms": 120.0,
            "bot_ratio": 0.05,
        }
        self._stds = {
            "requests_per_second": 10.0,
            "error_rate": 0.03,
            "p95_latency_ms": 80.0,
            "bot_ratio": 0.08,
        }

    def predict(self, features: WindowFeatures) -> PredictionResult:
        scores: dict[str, float] = {}
        for key in self._means:
            val = getattr(features, key)
            z = abs(val - self._means[key]) / max(self._stds[key], 1e-6)
            scores[key] = round(z, 3)

        max_z = max(scores.values()) if scores else 0.0
        is_anomaly = max_z > self.threshold

        return PredictionResult(
            window_end=features.window_end,
            is_anomaly=is_anomaly,
            anomaly_score=round(max_z, 4),
            model_name=self.name,
            model_version=self.version,
            features=features,
            explanation={"z_scores": scores, "threshold": self.threshold},
        )


class IsolationForestModel(AnomalyModel):
    """sklearn Isolation Forest — train with scripts/train.py."""

    name = "isolation_forest"
    version = "1.0.0"

    def __init__(self, contamination: float = 0.1) -> None:
        self.contamination = contamination
        self._forest = IsolationForest(
            contamination=contamination,
            random_state=42,
            n_estimators=100,
        )
        self._fitted = False

    def fit(self, X: np.ndarray) -> None:
        self._forest.fit(X)
        self._fitted = True

    def predict(self, features: WindowFeatures) -> PredictionResult:
        x = features_to_vector(features)
        if not self._fitted:
            # Untrained model falls back to permissive defaults
            return PredictionResult(
                window_end=features.window_end,
                is_anomaly=False,
                anomaly_score=0.0,
                model_name=self.name,
                model_version=self.version,
                features=features,
                explanation={"warning": "Model not trained — run scripts/train.py"},
            )

        raw_score = float(-self._forest.decision_function(x)[0])
        prediction = int(self._forest.predict(x)[0])  # -1 = anomaly
        is_anomaly = prediction == -1

        return PredictionResult(
            window_end=features.window_end,
            is_anomaly=is_anomaly,
            anomaly_score=round(raw_score, 4),
            model_name=self.name,
            model_version=self.version,
            features=features,
            explanation={"decision_function": raw_score},
        )


class ModelRegistry:
    """Loads the best available model from disk or falls back to baseline."""

    def __init__(self, models_dir: Path | str = "models") -> None:
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self._model: AnomalyModel | None = None
        self._load_best()

    def _load_best(self) -> None:
        candidates = [
            self.models_dir / "isolation_forest.joblib",
            self.models_dir / "custom_model.joblib",
        ]
        for path in candidates:
            if path.exists():
                self._model = joblib.load(path)
                return
        self._model = ZScoreModel()

    @property
    def model(self) -> AnomalyModel:
        if self._model is None:
            self._model = ZScoreModel()
        return self._model

    @property
    def is_trained(self) -> bool:
        return isinstance(self._model, IsolationForestModel) or any(
            (self.models_dir / f).exists()
            for f in ("isolation_forest.joblib", "custom_model.joblib")
        )

    def reload(self) -> None:
        self._load_best()

    def predict(self, features: WindowFeatures) -> PredictionResult:
        return self.model.predict(features)
