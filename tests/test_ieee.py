import numpy as np
import pandas as pd

from fraud_lab.ieee import prepare, temporal_split
from fraud_lab.model import train_model, replay, SklearnFraudModel
from helpers import make_synthetic_raw as _make_synthetic_raw
def test_ieee_prepare_and_temporal_split(tmp_path):
    raw = _make_synthetic_raw(tmp_path)
    out = tmp_path / "prepared.csv"
    df = prepare(raw_dir=raw, output=out, train_frac=0.7)
    assert len(df) == 2000
    assert "log_amount" in df.columns
    assert "has_identity" in df.columns

    train, test = temporal_split(df, train_frac=0.7)
    assert len(train) + len(test) == len(df)
    assert train["TransactionDT"].max() <= test["TransactionDT"].min()


def test_ieee_temporal_train_and_replay(tmp_path):
    raw = _make_synthetic_raw(tmp_path)
    out = tmp_path / "prepared.csv"
    prepare(raw_dir=raw, output=out)
    meta = __import__("json").loads((tmp_path / "meta.json").read_text())
    df = pd.read_csv(out)

    model, metrics = train_model(
        df,
        feature_columns=meta["feature_columns"],
        label_col="isFraud",
        train_frac=0.7,
    )
    assert metrics["test"]["f1"] >= 0.0

    _, replay_df = temporal_split(df, train_frac=0.7)
    results = replay(model, replay_df.head(200), label_col="isFraud", log_every=1000)
    assert results["n"] == 200
    assert "precision" in results
    assert "evaluation" in results
    assert "business" in results["evaluation"]
    assert "prediction_distribution" in results["evaluation"]
