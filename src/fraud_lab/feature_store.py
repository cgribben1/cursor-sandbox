from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import redis

from fraud_lab.ieee import DEFAULT_PREPARED, load_meta
from fraud_lab.storage import DEFAULT_DB_PATH, connect

DEFAULT_REDIS_URL = "redis://localhost:6379/0"
KEY_PREFIX = "fraud:txn:"


def redis_client(url: str = DEFAULT_REDIS_URL) -> redis.Redis:
    return redis.Redis.from_url(url, decode_responses=True)


def warm_redis(
    db_path: Path = DEFAULT_DB_PATH,
    redis_url: str = DEFAULT_REDIS_URL,
    *,
    batch_size: int = 5000,
) -> dict:
    """Populate Redis with pre-merged feature payloads from SQLite."""
    conn = connect(db_path)
    meta_path = db_path.parent / "meta.json"
    if not meta_path.exists():
        meta_path = Path("data/ieee/meta.json")
    meta = json.loads(meta_path.read_text())
    feature_columns = meta["feature_columns"]

    r = redis_client(redis_url)
    r.flushdb()

    total = conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
    offset = 0
    warmed = 0

    while offset < total:
        rows = conn.execute(
            'SELECT t.*, c.txn_count, c.mean_amt '
            "FROM transactions t "
            "LEFT JOIN card_stats c ON t.card1 = c.card1 "
            "LIMIT ? OFFSET ?",
            (batch_size, offset),
        ).fetchall()

        pipe = r.pipeline(transaction=False)
        for row in rows:
            payload = {col: row[col] for col in feature_columns if col in row.keys()}
            payload["card_txn_count"] = row["txn_count"]
            payload["card_mean_amt"] = row["mean_amt"]
            payload["TransactionID"] = row["TransactionID"]
            payload["isFraud"] = row["isFraud"]
            payload["TransactionAmt"] = row["TransactionAmt"]
            pipe.set(f"{KEY_PREFIX}{row['TransactionID']}", json.dumps(payload))
            warmed += 1
        pipe.execute()
        offset += batch_size

    conn.close()
    return {"warmed": warmed, "redis_url": redis_url}


def fetch_features_redis(
    r: redis.Redis,
    transaction_id: int,
    feature_columns: list[str],
) -> tuple[dict[str, float | int], float]:
    """Single Redis GET for pre-merged features. Returns (features, fetch_ms)."""
    start = time.perf_counter()
    raw = r.get(f"{KEY_PREFIX}{transaction_id}")
    fetch_ms = (time.perf_counter() - start) * 1000

    if raw is None:
        raise KeyError(f"Transaction {transaction_id} not found in Redis")

    payload = json.loads(raw)
    features = {col: payload[col] for col in feature_columns if col in payload}
    return features, fetch_ms


def seed_and_warm(
    prepared_path: Path = DEFAULT_PREPARED,
    db_path: Path = DEFAULT_DB_PATH,
    redis_url: str = DEFAULT_REDIS_URL,
    *,
    holdout_only: bool = False,
    train_frac: float = 0.7,
    materialize_feast_store: bool = True,
) -> dict:
    from fraud_lab.feast_integration import (
        apply_feast,
        export_feast_parquet,
        materialize_feast,
    )
    from fraud_lab.storage import seed_database

    db_info = seed_database(
        prepared_path,
        db_path,
        holdout_only=holdout_only,
        train_frac=train_frac,
    )
    meta = load_meta(prepared_path)
    (db_path.parent / "meta.json").write_text(json.dumps(meta, indent=2))

    parquet_path = export_feast_parquet(prepared_path)
    feast_info: dict = {"parquet": str(parquet_path)}

    if materialize_feast_store:
        apply_feast()
        materialize_feast()
        feast_info["materialized"] = True

    redis_info = warm_redis(db_path, redis_url)
    return {**db_info, **feast_info, **redis_info}
