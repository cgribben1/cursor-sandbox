import numpy as np
import pandas as pd


def make_synthetic_raw(tmp_path):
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
