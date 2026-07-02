from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from fraud_lab.features import FEATURE_COLUMNS as SIM_FEATURE_COLUMNS
from fraud_lab.features import feature_matrix as sim_feature_matrix
from fraud_lab.schemas import FraudScore, Transaction

REVIEW_THRESHOLD = 0.3
BLOCK_THRESHOLD = 0.7


def probability_to_action(prob: float) -> str:
    if prob >= BLOCK_THRESHOLD:
        return "block"
    if prob >= REVIEW_THRESHOLD:
        return "review"
    return "allow"


class RuleBasedModel:
    name = "rules"

    def predict(self, tx: Transaction) -> FraudScore:
        score = 0.0
        if tx.transactions_last_hour >= 5:
            score += 0.35
        if tx.device_is_new and tx.amount > 200:
            score += 0.30
        if tx.ip_country != tx.billing_country:
            score += 0.25
        if tx.amount < 5 and tx.transactions_last_hour >= 3:
            score += 0.40
        if tx.hour_of_day < 5 and tx.amount > 100:
            score += 0.15
        prob = min(score, 1.0)
        return FraudScore(
            transaction_id=tx.transaction_id,
            fraud_probability=round(prob, 4),
            is_fraud=prob >= REVIEW_THRESHOLD,
            model_name=self.name,
            action=probability_to_action(prob),
        )


class SklearnFraudModel:
    """Classifier that works with simulator or IEEE feature sets."""

    def __init__(
        self,
        estimator: str = "logistic",
        feature_columns: list[str] | None = None,
    ) -> None:
        self.name = estimator
        self.feature_columns = feature_columns or list(SIM_FEATURE_COLUMNS)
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

    def fit(self, X: pd.DataFrame, y: pd.Series) -> dict:
        self.pipeline.fit(X, y)
        self._fitted = True
        return self.evaluate(X, y, label="train")

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict_proba(X)[:, 1]

    def predict_row(self, row: pd.Series) -> FraudScore:
        if not self._fitted:
            raise RuntimeError("Model not trained")
        X = pd.DataFrame([row[self.feature_columns]])
        prob = float(self.predict_proba(X)[0])
        tx_id = str(row.get("TransactionID", row.get("transaction_id", "?")))
        return FraudScore(
            transaction_id=tx_id,
            fraud_probability=round(prob, 4),
            is_fraud=prob >= REVIEW_THRESHOLD,
            model_name=self.name,
            action=probability_to_action(prob),
        )

    def predict_transaction(self, tx: Transaction) -> FraudScore:
        from fraud_lab.features import transaction_to_features

        if not self._fitted:
            raise RuntimeError("Model not trained")
        row = pd.DataFrame([transaction_to_features(tx)])
        extra = ["category_id", "payment_id"]
        X = row[self.feature_columns] if "category_id" in self.feature_columns else row[
            SIM_FEATURE_COLUMNS + extra
        ]
        prob = float(self.predict_proba(X)[0])
        return FraudScore(
            transaction_id=tx.transaction_id,
            fraud_probability=round(prob, 4),
            is_fraud=prob >= REVIEW_THRESHOLD,
            model_name=self.name,
            action=probability_to_action(prob),
        )

    def evaluate(self, X: pd.DataFrame, y: pd.Series, label: str = "test") -> dict:
        probs = self.predict_proba(X)
        preds = (probs >= REVIEW_THRESHOLD).astype(int)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y, preds, average="binary", zero_division=0
        )
        return {
            "split": label,
            "precision": round(float(precision), 4),
            "recall": round(float(recall), 4),
            "f1": round(float(f1), 4),
            "fraud_rate": round(float(y.mean()), 4),
            "n": len(y),
        }

    def save(self, path: Path) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> SklearnFraudModel:
        return joblib.load(path)


def train_model(
    df: pd.DataFrame,
    feature_columns: list[str],
    label_col: str = "is_fraud",
    estimator: str = "logistic",
    split: str = "random",
    test_size: float = 0.2,
    train_frac: float = 0.7,
    time_col: str = "TransactionDT",
) -> tuple[SklearnFraudModel, dict]:
    X = df[feature_columns]
    y = df[label_col]

    model = SklearnFraudModel(estimator=estimator, feature_columns=feature_columns)

    if split == "temporal":
        from fraud_lab.ieee import temporal_split

        train_df, test_df = temporal_split(df, train_frac=train_frac, time_col=time_col)
        X_train, y_train = train_df[feature_columns], train_df[label_col]
        X_test, y_test = test_df[feature_columns], test_df[label_col]
        train_metrics = model.fit(X_train, y_train)
        test_metrics = model.evaluate(X_test, y_test, label="test (temporal)")
        test_metrics["split_dt"] = int(train_df[time_col].max())
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        train_metrics = model.fit(X_train, y_train)
        test_metrics = model.evaluate(X_test, y_test, label="test (random)")

    return model, {"train": train_metrics, "test": test_metrics}


def train_simulator_model(
    df: pd.DataFrame,
    estimator: str = "logistic",
    test_size: float = 0.2,
) -> tuple[SklearnFraudModel, dict]:
    extra = ["category_id", "payment_id"]
    feature_columns = list(SIM_FEATURE_COLUMNS) + extra
    return train_model(
        df,
        feature_columns=feature_columns,
        label_col="is_fraud",
        estimator=estimator,
        split="random",
        test_size=test_size,
    )


def replay(
    model: SklearnFraudModel,
    df: pd.DataFrame,
    label_col: str = "isFraud",
    rate: float = 0.0,
    limit: int | None = None,
    log_every: int = 500,
) -> dict:
    """Score transactions one-by-one as if arriving in real time."""
    import time

    rows = df.head(limit) if limit else df
    y_true: list[int] = []
    y_pred: list[int] = []
    actions: dict[str, int] = {"allow": 0, "review": 0, "block": 0}

    for i, (_, row) in enumerate(rows.iterrows(), 1):
        score = model.predict_row(row)
        actual = int(row[label_col])
        y_true.append(actual)
        y_pred.append(int(score.is_fraud))
        actions[score.action] += 1

        if i % log_every == 0:
            print(
                f"  [{i}/{len(rows)}] "
                f"last: P(fraud)={score.fraud_probability:.3f} "
                f"action={score.action} actual={actual}"
            )
        if rate > 0:
            time.sleep(1.0 / rate)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    return {
        "n": len(rows),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "fraud_rate": round(sum(y_true) / len(y_true), 4),
        "actions": actions,
    }
