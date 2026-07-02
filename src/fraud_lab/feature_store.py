from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import redis

from fraud_lab.feast_engineering import (
    offline_feature_columns,
    streaming_feature_columns,
)
from fraud_lab.ieee import DEFAULT_PREPARED, load_meta
from fraud_lab.storage import DEFAULT_DB_PATH, connect

DEFAULT_REDIS_URL = "redis://localhost:6379/0"
KEY_PREFIX = "fraud:txn:"
STREAM_TXN_PREFIX = "stream:txn:"


def redis_client(url: str = DEFAULT_REDIS_URL) -> redis.Redis:
    return redis.Redis.from_url(url, decode_responses=True)


def _offline_payload(row, feature_columns: list[str]) -> dict:
    """Static features + routing keys for stream merge (no velocity)."""
    offline_cols = offline_feature_columns(feature_columns)
    payload = {col: row[col] for col in offline_cols if col in row.keys()}
    for key in ("TransactionID", "card1", "TransactionDT", "TransactionAmt"):
        if key in row.keys():
            payload[key] = row[key]
    return payload


def warm_redis(
    db_path: Path = DEFAULT_DB_PATH,
    redis_url: str = DEFAULT_REDIS_URL,
    *,
    batch_size: int = 5000,
) -> dict:
    """Populate Redis with offline feature payloads from SQLite (no velocity)."""
    conn = connect(db_path)
    meta_path = db_path.parent / "meta.json"
    if not meta_path.exists():
        meta_path = Path("data/ieee/meta.json")
    meta = json.loads(meta_path.read_text())
    feature_columns = meta["feature_columns"]
    offline_cols = offline_feature_columns(feature_columns)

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
            payload = {col: row[col] for col in offline_cols if col in row.keys()}
            payload["TransactionID"] = row["TransactionID"]
            payload["card1"] = row["card1"]
            payload["TransactionDT"] = row["TransactionDT"]
            payload["TransactionAmt"] = row["TransactionAmt"]
            payload["card_txn_count"] = row["txn_count"]
            payload["card_mean_amt"] = row["mean_amt"]
            pipe.set(f"{KEY_PREFIX}{row['TransactionID']}", json.dumps(payload))
            warmed += 1
        pipe.execute()
        offset += batch_size

    conn.close()
    return {"warmed": warmed, "redis_url": redis_url, "offline_only": True}


def fetch_features_offline_redis(
    r: redis.Redis,
    transaction_id: int,
    feature_columns: list[str],
) -> tuple[dict[str, float | int], float]:
    """Offline/static features from Redis DB 0."""
    start = time.perf_counter()
    raw = r.get(f"{KEY_PREFIX}{transaction_id}")
    fetch_ms = (time.perf_counter() - start) * 1000

    if raw is None:
        raise KeyError(f"Transaction {transaction_id} not found in offline Redis")

    payload = json.loads(raw)
    offline_cols = offline_feature_columns(feature_columns)
    features = {col: payload[col] for col in offline_cols if col in payload}
    return features, fetch_ms


def fetch_streaming_features_redis(
    r: redis.Redis,
    transaction_id: int,
    feature_columns: list[str],
) -> tuple[dict[str, float | int], float]:
    """Velocity features written by the stream consumer (Redis stream DB)."""
    start = time.perf_counter()
    raw = r.get(f"{STREAM_TXN_PREFIX}{transaction_id}")
    fetch_ms = (time.perf_counter() - start) * 1000

    if raw is None:
        raise KeyError(
            f"Streaming features for transaction {transaction_id} not found — "
            "has the Kafka consumer processed this event?"
        )

    payload = json.loads(raw)
    stream_cols = streaming_feature_columns(feature_columns)
    features = {col: payload[col] for col in stream_cols if col in payload}
    return features, fetch_ms


def fetch_features_hybrid(
    offline_r: redis.Redis,
    stream_r: redis.Redis,
    transaction_id: int,
    feature_columns: list[str],
) -> tuple[dict[str, float | int], float]:
    """Merge offline Redis (DB 0) + streaming Redis (DB 1) for inference."""
    start = time.perf_counter()
    offline, _ = fetch_features_offline_redis(offline_r, transaction_id, feature_columns)
    streaming, _ = fetch_streaming_features_redis(stream_r, transaction_id, feature_columns)
    fetch_ms = (time.perf_counter() - start) * 1000
    return {**offline, **streaming}, fetch_ms


def fetch_features_redis(
    r: redis.Redis,
    transaction_id: int,
    feature_columns: list[str],
) -> tuple[dict[str, float | int], float]:
    """Legacy: offline-only Redis lookup."""
    return fetch_features_offline_redis(r, transaction_id, feature_columns)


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
