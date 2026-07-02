import json

import pytest

from fraud_lab.feature_store import fetch_features_redis, redis_client, warm_redis
from fraud_lab.feast_engineering import offline_feature_columns
from fraud_lab.ieee import prepare
from fraud_lab.storage import connect, fetch_features_db, seed_database
from helpers import make_synthetic_raw as _make_synthetic_raw


@pytest.fixture
def seeded_db(tmp_path):
    raw = _make_synthetic_raw(tmp_path)
    prepared = tmp_path / "prepared.csv"
    prepare(raw_dir=raw, output=prepared)
    db_path = tmp_path / "fraud.db"
    seed_database(prepared, db_path)
    meta = json.loads((tmp_path / "meta.json").read_text())
    return db_path, meta, prepared


def test_db_fetch_returns_offline_features_only(seeded_db):
    db_path, meta, _ = seeded_db
    conn = connect(db_path)
    features, fetch_ms = fetch_features_db(conn, 1, meta["feature_columns"])
    assert "TransactionAmt" in features
    assert fetch_ms >= 0
    assert "txns_last_hour" not in features
    assert "amt_vs_card_mean" not in features


def test_redis_and_db_return_same_model_features(seeded_db):
    pytest.importorskip("redis")
    try:
        redis_client("redis://localhost:6379/15").ping()
    except Exception:
        pytest.skip("Redis not available")

    db_path, meta, _ = seeded_db
    warm_redis(db_path, "redis://localhost:6379/15")
    conn = connect(db_path)
    r = redis_client("redis://localhost:6379/15")

    offline_cols = offline_feature_columns(meta["feature_columns"])
    for txn_id in range(1, 11):
        db_features, _ = fetch_features_db(conn, txn_id, meta["feature_columns"])
        redis_features, _ = fetch_features_redis(r, txn_id, meta["feature_columns"])
        for col in offline_cols:
            assert db_features[col] == redis_features[col]

    r.flushdb()
