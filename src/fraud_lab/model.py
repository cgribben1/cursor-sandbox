from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from fraud_lab.features import FEATURE_COLUMNS, feature_matrix, transaction_to_features
from fraud_lab.schemas import FraudScore, Transaction

# Business thresholds
REVIEW_THRESHOLD = 0.3
BLOCK_THRESHOLD = 0.7


def probability_to_action(prob: float) -> str:
    if prob >= BLOCK_THRESHOLD:
        return "block"
    if prob >= REVIEW_THRESHOLD:
        return "review"
    return "allow"


class RuleBasedModel:
    """Lab 0 baseline — hand-written rules before any ML."""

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
            score += 0.40  # card testing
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
    """Logistic regression or random forest classifier."""

    def __init__(self, estimator: str = "logistic") -> None:
        self.name = estimator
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

    def predict_transaction(self, tx: Transaction) -> FraudScore:
        if not self._fitted:
            raise RuntimeError("Model not trained — run scripts/train.py first")
        row = pd.DataFrame([transaction_to_features(tx)])
        extra = ["category_id", "payment_id"]
        X = row[FEATURE_COLUMNS + extra]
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
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "fraud_rate": round(y.mean(), 4),
        }

    def save(self, path: Path) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> SklearnFraudModel:
        return joblib.load(path)


def train_model(
    df: pd.DataFrame,
    estimator: str = "logistic",
    test_size: float = 0.2,
) -> tuple[SklearnFraudModel, dict]:
    X = feature_matrix(df)
    y = df["is_fraud"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    model = SklearnFraudModel(estimator=estimator)
    train_metrics = model.fit(X_train, y_train)
    test_metrics = model.evaluate(X_test, y_test, label="test")
    return model, {"train": train_metrics, "test": test_metrics}
