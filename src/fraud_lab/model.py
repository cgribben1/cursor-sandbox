from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from fraud_lab.metrics import (
    BLOCK_THRESHOLD,
    REVIEW_THRESHOLD,
    CostConfig,
    ThresholdConfig,
    actions_from_probs,
    build_evaluation_bundle,
    compute_model_metrics,
)
from fraud_lab.schemas import FraudScore


def probability_to_action(
    prob: float,
    review_threshold: float = REVIEW_THRESHOLD,
    block_threshold: float = BLOCK_THRESHOLD,
) -> str:
    if prob >= block_threshold:
        return "block"
    if prob >= review_threshold:
        return "review"
    return "allow"


class SklearnFraudModel:
    """Classifier for IEEE-CIS feature sets."""

    def __init__(
        self,
        estimator: str = "logistic",
        feature_columns: list[str] | None = None,
        review_threshold: float = REVIEW_THRESHOLD,
        block_threshold: float = BLOCK_THRESHOLD,
    ) -> None:
        self.name = estimator
        if not feature_columns:
            raise ValueError("feature_columns is required")
        self.feature_columns = feature_columns
        self.review_threshold = review_threshold
        self.block_threshold = block_threshold
        if estimator == "logistic":
            clf = LogisticRegression(class_weight="balanced", max_iter=1000)
        else:
            clf = RandomForestClassifier(
                n_estimators=100, class_weight="balanced", random_state=42
            )
        self.pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", clf),
        ])
        self._fitted = False

    @property
    def thresholds(self) -> ThresholdConfig:
        return ThresholdConfig(
            review_threshold=self.review_threshold,
            block_threshold=self.block_threshold,
        )

    def fit(self, X: pd.DataFrame, y: pd.Series) -> dict:
        self.pipeline.fit(X, y)
        self._fitted = True
        return self.evaluate(X, y, label="train")

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict_proba(X)[:, 1]

    def score_dataframe(
        self,
        df: pd.DataFrame,
        *,
        label_col: str = "isFraud",
        amount_col: str = "TransactionAmt",
    ) -> dict:
        if not self._fitted:
            raise RuntimeError("Model not trained")
        probs = self.predict_proba(df[self.feature_columns])

        y_true = df[label_col].to_numpy()
        amounts = (
            df[amount_col].to_numpy()
            if amount_col in df.columns
            else np.zeros(len(df))
        )
        return build_evaluation_bundle(
            y_true,
            probs,
            amounts,
            label="holdout",
            thresholds=self.thresholds,
        )

    def predict_row(self, row: pd.Series) -> FraudScore:
        if not self._fitted:
            raise RuntimeError("Model not trained")
        X = pd.DataFrame([row[self.feature_columns]])
        prob = float(self.predict_proba(X)[0])
        tx_id = str(row.get("TransactionID", "?"))
        return FraudScore(
            transaction_id=tx_id,
            fraud_probability=round(prob, 4),
            is_fraud=prob >= self.review_threshold,
            model_name=self.name,
            action=probability_to_action(
                prob,
                self.review_threshold,
                self.block_threshold,
            ),
        )

    def evaluate(self, X: pd.DataFrame, y: pd.Series, label: str = "test") -> dict:
        probs = self.predict_proba(X)
        return compute_model_metrics(
            y.to_numpy(),
            probs,
            label=label,
            review_threshold=self.review_threshold,
        )

    def save(self, path: Path) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> SklearnFraudModel:
        return joblib.load(path)


def train_model(
    df: pd.DataFrame,
    feature_columns: list[str],
    label_col: str = "isFraud",
    estimator: str = "logistic",
    train_frac: float = 0.7,
    time_col: str = "TransactionDT",
    review_threshold: float = REVIEW_THRESHOLD,
    block_threshold: float = BLOCK_THRESHOLD,
) -> tuple[SklearnFraudModel, dict]:
    from fraud_lab.ieee import temporal_split

    model = SklearnFraudModel(
        estimator=estimator,
        feature_columns=feature_columns,
        review_threshold=review_threshold,
        block_threshold=block_threshold,
    )

    train_df, test_df = temporal_split(df, train_frac=train_frac, time_col=time_col)
    X_train, y_train = train_df[feature_columns], train_df[label_col]
    X_test, y_test = test_df[feature_columns], test_df[label_col]
    train_metrics = model.fit(X_train, y_train)
    test_metrics = model.evaluate(X_test, y_test, label="test (temporal)")
    test_metrics["split_dt"] = int(train_df[time_col].max())

    return model, {"train": train_metrics, "test": test_metrics}


def replay(
    model: SklearnFraudModel,
    df: pd.DataFrame,
    label_col: str = "isFraud",
    amount_col: str = "TransactionAmt",
    rate: float = 0.0,
    limit: int | None = None,
    log_every: int = 500,
    costs: CostConfig | None = None,
    measure_latency: bool = False,
) -> dict:
    """Score holdout transactions; batch by default, optional per-row pacing."""
    rows = df.head(limit) if limit else df
    n = len(rows)

    if rate > 0 or measure_latency:
        y_true: list[int] = []
        y_pred: list[int] = []
        probs_list: list[float] = []
        amounts_list: list[float] = []
        actions_list: list[str] = []
        latency_ms: list[float] = []
        start = time.perf_counter()

        for i, (_, row) in enumerate(rows.iterrows(), 1):
            t0 = time.perf_counter()
            score = model.predict_row(row)
            latency_ms.append((time.perf_counter() - t0) * 1000)
            actual = int(row[label_col])
            y_true.append(actual)
            y_pred.append(int(score.is_fraud))
            probs_list.append(score.fraud_probability)
            amounts_list.append(float(row.get(amount_col, 0)))
            actions_list.append(score.action)

            if i % log_every == 0:
                print(
                    f"  [{i}/{n}] "
                    f"last: P(fraud)={score.fraud_probability:.3f} "
                    f"action={score.action} actual={actual}"
                )
            if rate > 0:
                time.sleep(1.0 / rate)

        wall_clock = time.perf_counter() - start
        bundle = build_evaluation_bundle(
            np.array(y_true),
            np.array(probs_list),
            np.array(amounts_list),
            label="replay",
            costs=costs,
            thresholds=model.thresholds,
            wall_clock_seconds=wall_clock,
            latency_ms=latency_ms,
            mode="streaming_replay",
        )
    else:
        start = time.perf_counter()
        bundle = model.score_dataframe(rows, label_col=label_col, amount_col=amount_col)
        bundle["model"]["split"] = "replay"
        if costs is not None:
            probs = model.predict_proba(rows[model.feature_columns])
            amounts = (
                rows[amount_col].to_numpy()
                if amount_col in rows.columns
                else np.zeros(n)
            )
            actions = actions_from_probs(probs, model.thresholds)
            from fraud_lab.metrics import compute_business_metrics

            bundle["business"] = compute_business_metrics(
                rows[label_col].to_numpy(),
                probs,
                amounts,
                actions,
                costs,
            )
        if log_every and n >= log_every:
            probs = model.predict_proba(rows[model.feature_columns])
            actions = actions_from_probs(probs, model.thresholds)
            y_true_arr = rows[label_col].to_numpy()
            for i in range(log_every, n + 1, log_every):
                idx = i - 1
                print(
                    f"  [{i}/{n}] "
                    f"last: P(fraud)={probs[idx]:.3f} "
                    f"action={actions[idx]} actual={int(y_true_arr[idx])}"
                )

        wall_clock = time.perf_counter() - start
        bundle["system"] = {
            "mode": "batch_replay",
            "wall_clock_seconds": round(wall_clock, 3),
            "throughput_tps": round(n / wall_clock, 2) if wall_clock > 0 else None,
            "n_scored": n,
            "error_count": 0,
            "error_rate": 0.0,
            "latency_ms": None,
        }

    result = {
        "n": bundle["model"]["n"],
        "precision": bundle["model"]["precision"],
        "recall": bundle["model"]["recall"],
        "f1": bundle["model"]["f1"],
        "fraud_rate": bundle["model"]["fraud_rate"],
        "actions": bundle["prediction_distribution"]["actions"],
        "evaluation": bundle,
    }
    return result
