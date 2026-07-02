import numpy as np
import pandas as pd

from fraud_lab.feast_engineering import ENGINEERED_COLUMNS, engineer_features


def test_engineer_adds_velocity_columns():
    df = pd.DataFrame({
        "TransactionID": [1, 2, 3, 4],
        "TransactionDT": [1000, 1100, 5000, 5100],
        "TransactionAmt": [10.0, 20.0, 30.0, 40.0],
        "card1": [1, 1, 1, 2],
        "P_emaildomain": [0, 0, 1, 0],
        "R_emaildomain": [0, 1, 1, 0],
        "hour": [12, 13, 14, 15],
    })
    out = engineer_features(df)
    for col in ENGINEERED_COLUMNS:
        assert col in out.columns
    # card 1: two txns 100s apart within 30min window
    assert out.loc[out["TransactionID"] == 2, "txns_last_30min"].iloc[0] == 2


def test_velocity_excludes_other_cards():
    df = pd.DataFrame({
        "TransactionID": [1, 2],
        "TransactionDT": [1000, 1100],
        "TransactionAmt": [10.0, 20.0],
        "card1": [1, 2],
        "P_emaildomain": [0, 0],
        "R_emaildomain": [0, 0],
        "hour": [1, 2],
    })
    out = engineer_features(df)
    assert out.loc[out["TransactionID"] == 2, "txns_last_hour"].iloc[0] == 1
