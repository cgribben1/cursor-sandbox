import numpy as np
import pandas as pd

from fraud_lab.ieee import prepare, temporal_split
from fraud_lab.model import train_model, replay, SklearnFraudModel


def _make_synthetic_raw(tmp_path):
    """Minimal IEEE-shaped raw files for testing without Kaggle."""
    n = 2000
    rng = np.random.default_rng(42)
    txn = pd.DataFrame({
        "TransactionID": range(1, n + 1),
        "TransactionDT": np.sort(rng.integers(0, 2_000_000, n)),
        "TransactionAmt": rng.lognormal(3, 1, n).round(2),
        "ProductCD": rng.choice(["W", "C", "H", "S", "R"], n),
        "card1": rng.integers(1000, 9999, n),
        "card2": rng.integers(100, 999, n),
        "card3": rng.integers(100, 999, n),
        "card5": rng.integers(100, 999, n),
        "addr1": rng.integers(100, 999, n),
        "dist1": rng.integers(1, 100, n),
        "P_emaildomain": rng.choice(["gmail.com", "yahoo.com", "outlook.com"], n),
        "R_emaildomain": rng.choice(["gmail.com", "yahoo.com", "outlook.com"], n),
        "C1": rng.integers(1, 5, n),
        "C2": rng.integers(1, 5, n),
        "C3": rng.integers(1, 5, n),
        "C4": rng.integers(1, 5, n),
        "C5": rng.integers(1, 5, n),
        "C13": rng.integers(1, 5, n),
        "C14": rng.integers(1, 5, n),
        "D1": rng.uniform(0, 30, n),
        "D2": rng.uniform(0, 30, n),
        "D3": rng.uniform(0, 30, n),
        "D4": rng.uniform(0, 30, n),
        "D15": rng.uniform(0, 30, n),
        "isFraud": rng.choice([0, 1], n, p=[0.965, 0.035]),
    })
    # Make late high-amount txns more fraudulent
    late = txn["TransactionDT"] > txn["TransactionDT"].quantile(0.7)
    txn.loc[late & (txn["TransactionAmt"] > 500), "isFraud"] = 1

    identity_ids = txn.sample(500, random_state=1)["TransactionID"]
    identity = pd.DataFrame({
        "TransactionID": identity_ids,
        "id_01": rng.uniform(0, 100, 500),
        "id_02": rng.uniform(0, 100, 500),
        "id_03": rng.uniform(0, 100, 500),
        "id_04": rng.uniform(0, 100, 500),
        "id_05": rng.uniform(0, 100, 500),
        "id_12": rng.uniform(0, 100, 500),
        "id_13": rng.uniform(0, 100, 500),
        "id_14": rng.uniform(0, 100, 500),
        "id_15": rng.uniform(0, 100, 500),
        "id_16": rng.uniform(0, 100, 500),
        "id_17": rng.uniform(0, 100, 500),
        "id_18": rng.uniform(0, 100, 500),
        "DeviceType": rng.choice(["desktop", "mobile"], 500),
        "DeviceInfo": rng.choice(["Windows", "iOS", "Android"], 500),
    })

    raw = tmp_path / "raw"
    raw.mkdir(parents=True)
    txn.to_csv(raw / "train_transaction.csv", index=False)
    identity.to_csv(raw / "train_identity.csv", index=False)
    return raw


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
        split="temporal",
        train_frac=0.7,
    )
    assert metrics["test"]["f1"] >= 0.0

    _, replay_df = temporal_split(df, train_frac=0.7)
    results = replay(model, replay_df.head(200), label_col="isFraud", log_every=1000)
    assert results["n"] == 200
    assert "precision" in results


def test_simulator_still_works():
    from fraud_lab.simulator import generate_transactions
    from fraud_lab.features import transactions_to_dataframe
    from fraud_lab.model import train_simulator_model

    txs = generate_transactions(n=500, seed=1)
    df = transactions_to_dataframe(txs)
    model, metrics = train_simulator_model(df)
    assert metrics["test"]["f1"] >= 0.0
