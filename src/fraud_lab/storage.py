from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import pandas as pd

from fraud_lab.ieee import DEFAULT_PREPARED, load_meta

DEFAULT_DB_PATH = Path("data/fraud.db")


def connect(db_path: Path | str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def _transaction_columns(feature_columns: list[str]) -> list[str]:
    base = ["TransactionID", "TransactionDT", "TransactionAmt", "isFraud", "card1"]
    seen = set(base)
    cols = list(base)
    for col in feature_columns:
        if col not in seen:
            cols.append(col)
            seen.add(col)
    return cols


def init_schema(conn: sqlite3.Connection, feature_columns: list[str]) -> None:
    cols = _transaction_columns(feature_columns)
    col_defs = []
    for col in cols:
        if col in {"TransactionID", "TransactionDT", "isFraud", "card1", "ProductCD",
                   "P_emaildomain", "R_emaildomain", "DeviceType", "has_identity", "hour"}:
            col_defs.append(f'"{col}" INTEGER')
        else:
            col_defs.append(f'"{col}" REAL')

    conn.execute(f"""
        CREATE TABLE IF NOT EXISTS transactions (
            {", ".join(col_defs)},
            PRIMARY KEY ("TransactionID")
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS card_stats (
            card1 INTEGER PRIMARY KEY,
            txn_count INTEGER NOT NULL,
            mean_amt REAL NOT NULL
        )
    """)
    conn.execute(
        'CREATE INDEX IF NOT EXISTS idx_transactions_card1 ON transactions("card1")'
    )
    conn.commit()


def seed_database(
    prepared_path: Path = DEFAULT_PREPARED,
    db_path: Path = DEFAULT_DB_PATH,
    *,
    holdout_only: bool = False,
    train_frac: float = 0.7,
) -> dict:
    """Load prepared IEEE data into SQLite + compute card_stats aggregates."""
    meta = load_meta(prepared_path)
    feature_columns = meta["feature_columns"]
    df = pd.read_csv(prepared_path)

    if holdout_only:
        from fraud_lab.ieee import temporal_split

        _, df = temporal_split(df, train_frac=train_frac, time_col=meta["time_col"])

    conn = connect(db_path)
    init_schema(conn, feature_columns)

    conn.execute("DELETE FROM transactions")
    conn.execute("DELETE FROM card_stats")

    cols = _transaction_columns(feature_columns)
    placeholders = ", ".join("?" for _ in cols)
    col_names = ", ".join(f'"{c}"' for c in cols)

    rows = [tuple(row[c] for c in cols) for _, row in df.iterrows()]
    conn.executemany(
        f"INSERT INTO transactions ({col_names}) VALUES ({placeholders})",
        rows,
    )

    card_stats = (
        df.groupby("card1")
        .agg(txn_count=("TransactionID", "count"), mean_amt=("TransactionAmt", "mean"))
        .reset_index()
    )
    conn.executemany(
        "INSERT INTO card_stats (card1, txn_count, mean_amt) VALUES (?, ?, ?)",
        [
            (int(r.card1), int(r.txn_count), float(r.mean_amt))
            for r in card_stats.itertuples(index=False)
        ],
    )
    conn.commit()
    conn.close()

    return {
        "db_path": str(db_path),
        "rows": len(df),
        "cards": len(card_stats),
        "feature_columns": feature_columns,
    }


def fetch_features_db(
    conn: sqlite3.Connection,
    transaction_id: int,
    feature_columns: list[str],
) -> tuple[dict[str, float | int], float]:
    """Fetch features via DB lookups (txn + card_stats + velocity scan)."""
    start = time.perf_counter()

    txn = conn.execute(
        'SELECT * FROM transactions WHERE "TransactionID" = ?',
        (transaction_id,),
    ).fetchone()
    if txn is None:
        raise KeyError(f"Transaction {transaction_id} not found in database")

    card1 = int(txn["card1"])
    txn_dt = int(txn["TransactionDT"])

    card_stats = conn.execute(
        "SELECT txn_count, mean_amt FROM card_stats WHERE card1 = ?",
        (card1,),
    ).fetchone()

    # Simulates an expensive aggregation query at request time (no precompute)
    conn.execute(
        'SELECT COUNT(*) FROM transactions WHERE card1 = ? '
        'AND "TransactionDT" BETWEEN ? AND ?',
        (card1, txn_dt - 3600, txn_dt),
    ).fetchone()

    fetch_ms = (time.perf_counter() - start) * 1000

    features = {col: txn[col] for col in feature_columns if col in txn.keys()}
    if card_stats:
        features["card_txn_count"] = int(card_stats["txn_count"])
        features["card_mean_amt"] = float(card_stats["mean_amt"])

    return features, fetch_ms


def get_transaction_labels(
    conn: sqlite3.Connection,
    transaction_ids: list[int],
) -> pd.DataFrame:
    placeholders = ", ".join("?" for _ in transaction_ids)
    rows = conn.execute(
        f'SELECT "TransactionID", "isFraud", "TransactionAmt" FROM transactions '
        f'WHERE "TransactionID" IN ({placeholders})',
        transaction_ids,
    ).fetchall()
    return pd.DataFrame(rows, columns=["TransactionID", "isFraud", "TransactionAmt"])
