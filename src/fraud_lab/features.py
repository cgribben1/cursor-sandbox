from __future__ import annotations

import pandas as pd

from fraud_lab.schemas import Transaction

FEATURE_COLUMNS = [
    "amount",
    "account_age_days",
    "transactions_last_hour",
    "transactions_last_day",
    "hour_of_day",
    "device_is_new",
    "country_mismatch",
    "is_night",  # 0-5am — higher fraud risk
    "amount_z_account",  # amount vs typical (proxy: log amount)
]

CATEGORY_MAP = {c: i for i, c in enumerate(["electronics", "groceries", "clothing", "home", "digital"])}
PAYMENT_MAP = {p: i for i, p in enumerate(["card", "paypal", "apple_pay"])}


def transaction_to_features(tx: Transaction) -> dict:
    return {
        "amount": tx.amount,
        "account_age_days": tx.account_age_days,
        "transactions_last_hour": tx.transactions_last_hour,
        "transactions_last_day": tx.transactions_last_day,
        "hour_of_day": tx.hour_of_day,
        "device_is_new": int(tx.device_is_new),
        "country_mismatch": int(tx.ip_country != tx.billing_country),
        "is_night": int(tx.hour_of_day < 6),
        "amount_z_account": tx.amount / max(tx.account_age_days, 1),
        "category_id": CATEGORY_MAP.get(tx.category, 0),
        "payment_id": PAYMENT_MAP.get(tx.payment_method, 0),
    }


def transactions_to_dataframe(transactions: list[Transaction]) -> pd.DataFrame:
    rows = []
    for tx in transactions:
        row = transaction_to_features(tx)
        row["is_fraud"] = int(tx.is_fraud)
        row["transaction_id"] = tx.transaction_id
        rows.append(row)
    return pd.DataFrame(rows)


def feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    extra = ["category_id", "payment_id"]
    cols = FEATURE_COLUMNS + extra
    return df[cols]
