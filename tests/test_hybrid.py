import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from fraud_lab.api import create_app
from fraud_lab.feature_store import fetch_features_hybrid, redis_client, warm_redis
from fraud_lab.ieee import prepare, temporal_split
from fraud_lab.kafka_events import InMemoryEventBus, TransactionEvent, start_consumer_thread
from fraud_lab.model import train_model
from fraud_lab.storage import connect, seed_database
from fraud_lab.stream_state import StreamState
from helpers import make_synthetic_raw as _make_synthetic_raw


@pytest.fixture
def hybrid_fixture(tmp_path):
    raw = _make_synthetic_raw(tmp_path)
    prepared = tmp_path / "prepared.csv"
    prepare(raw_dir=raw, output=prepared)
    meta = json.loads((tmp_path / "meta.json").read_text())
    db_path = tmp_path / "fraud.db"
    redis_url = "redis://localhost:6379/15"
    seed_database(prepared, db_path, holdout_only=True, train_frac=0.7)
    warm_redis(db_path, redis_url)

    df = pd.read_csv(prepared)
    train_df, holdout = temporal_split(df, train_frac=0.7, time_col="TransactionDT")
    state = StreamState(redis_url)
    state.reset()
    state.warm_from_dataframe(train_df)

    return {
        "prepared": prepared,
        "meta": meta,
        "db_path": db_path,
        "redis_url": redis_url,
        "state": state,
        "holdout": holdout.sort_values("TransactionDT").head(20),
        "df": df,
    }


def test_hybrid_fetch_merges_offline_and_streaming(hybrid_fixture):
    pytest.importorskip("redis")
    try:
        redis_client(hybrid_fixture["redis_url"]).ping()
    except Exception:
        pytest.skip("Redis not available")

    state = hybrid_fixture["state"]
    row = hybrid_fixture["holdout"].iloc[0]
    state.process_event(
        card1=int(row["card1"]),
        transaction_dt=int(row["TransactionDT"]),
        transaction_id=int(row["TransactionID"]),
        amount=float(row["TransactionAmt"]),
    )

    offline_r = redis_client(hybrid_fixture["redis_url"])
    features, _ = fetch_features_hybrid(
        offline_r,
        state.stream_redis,
        int(row["TransactionID"]),
        hybrid_fixture["meta"]["feature_columns"],
    )
    assert "email_mismatch" in features or "card1" in features
    assert "txns_last_hour" in features
    assert features["txns_last_hour"] == int(row["txns_last_hour"])

    state.reset()
    offline_r.flushdb()


def test_hybrid_api_via_kafka_memory_bus(hybrid_fixture, tmp_path):
    pytest.importorskip("redis")
    try:
        redis_client(hybrid_fixture["redis_url"]).ping()
    except Exception:
        pytest.skip("Redis not available")

    meta = hybrid_fixture["meta"]
    df = hybrid_fixture["df"]
    model, _ = train_model(df, feature_columns=meta["feature_columns"], label_col="isFraud")
    model_path = tmp_path / "model.joblib"
    model.save(model_path)

    state = hybrid_fixture["state"]
    bus = InMemoryEventBus()
    stop = __import__("threading").Event()
    start_consumer_thread(bus, state, stop_event=stop)

    row = hybrid_fixture["holdout"].iloc[0]
    bus.publish("fraud.transactions", TransactionEvent.from_row(row))
    assert state.wait_for_streaming_features(int(row["TransactionID"]), timeout_s=2.0)

    app = create_app(
        model_path=model_path,
        feature_source="hybrid",
        db_path=hybrid_fixture["db_path"],
        redis_url=hybrid_fixture["redis_url"],
        prepared_path=hybrid_fixture["prepared"],
    )
    with TestClient(app) as client:
        resp = client.post("/score", json={"transaction_id": int(row["TransactionID"])})
    assert resp.status_code == 200
    assert 0 <= resp.json()["fraud_probability"] <= 1
    assert resp.json()["feature_source"] == "hybrid"

    stop.set()
    state.reset()
    redis_client(hybrid_fixture["redis_url"]).flushdb()
