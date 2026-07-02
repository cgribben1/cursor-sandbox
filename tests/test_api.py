import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from fraud_lab.api import create_app
from fraud_lab.feature_store import fetch_features_redis, redis_client, warm_redis
from fraud_lab.ieee import prepare
from fraud_lab.model import train_model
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


def test_db_fetch_returns_features(seeded_db):
    db_path, meta, _ = seeded_db
    conn = connect(db_path)
    features, fetch_ms = fetch_features_db(conn, 1, meta["feature_columns"])
    assert "TransactionAmt" in features
    assert fetch_ms >= 0
    assert "txns_last_hour" in features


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

    for txn_id in range(1, 11):
        db_features, _ = fetch_features_db(conn, txn_id, meta["feature_columns"])
        redis_features, _ = fetch_features_redis(r, txn_id, meta["feature_columns"])
        for col in meta["feature_columns"]:
            assert db_features[col] == redis_features[col]

    r.flushdb()


def test_api_score_db_vs_redis(seeded_db, tmp_path):
    pytest.importorskip("redis")
    try:
        redis_client("redis://localhost:6379/15").ping()
    except Exception:
        pytest.skip("Redis not available")

    db_path, meta, prepared = seeded_db
    df = pd.read_csv(prepared)
    model, _ = train_model(df, feature_columns=meta["feature_columns"], label_col="isFraud")
    model_path = tmp_path / "model.joblib"
    model.save(model_path)

    warm_redis(db_path, "redis://localhost:6379/15")

    db_app = create_app(
        model_path=model_path,
        feature_source="db",
        db_path=db_path,
        prepared_path=prepared,
    )
    redis_app = create_app(
        model_path=model_path,
        feature_source="redis",
        db_path=db_path,
        redis_url="redis://localhost:6379/15",
        prepared_path=prepared,
    )

    with TestClient(db_app) as db_client, TestClient(redis_app) as redis_client_api:
        db_resp = db_client.post("/score", json={"transaction_id": 1})
        redis_resp = redis_client_api.post("/score", json={"transaction_id": 1})

    assert db_resp.status_code == 200
    assert redis_resp.status_code == 200
    assert db_resp.json()["fraud_probability"] == redis_resp.json()["fraud_probability"]
    assert "fetch_latency_ms" in db_resp.json()
    assert "fetch_latency_ms" in redis_resp.json()

    redis_client("redis://localhost:6379/15").flushdb()
