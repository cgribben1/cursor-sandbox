import json

import pandas as pd
import pytest

from fraud_lab.ieee import prepare, temporal_split
from fraud_lab.model import train_model
from fraud_lab.stream_replay import replay_stream
from fraud_lab.stream_state import StreamState
from helpers import make_synthetic_raw as _make_synthetic_raw


@pytest.fixture
def prepared_small(tmp_path):
    raw = _make_synthetic_raw(tmp_path)
    out = tmp_path / "prepared.csv"
    prepare(raw_dir=raw, output=out)
    return out


def test_stream_velocity_increments():
    pytest.importorskip("redis")
    try:
        StreamState("redis://localhost:6379/15")._redis.ping()
    except Exception:
        pytest.skip("Redis not available")

    state = StreamState("redis://localhost:6379/15")
    state.reset()
    card = 42
    state.append_event(card, 1000, 1)
    state.update_amount_stats(card, 10.0)
    state.append_event(card, 1100, 2)
    vel = state.velocity(card, 1100)
    assert vel.txns_last_hour == 2
    state.reset()


def test_stream_matches_batch_velocity_on_sample(prepared_small):
    pytest.importorskip("redis")
    try:
        StreamState("redis://localhost:6379/15")._redis.ping()
    except Exception:
        pytest.skip("Redis not available")

    meta = json.loads((prepared_small.parent / "meta.json").read_text())
    df = pd.read_csv(prepared_small)
    train_df, holdout = temporal_split(df, train_frac=0.7, time_col="TransactionDT")
    holdout = holdout.sort_values("TransactionDT").head(20)

    state = StreamState("redis://localhost:6379/15")
    state.reset()
    state.warm_from_dataframe(train_df)

    for _, row in holdout.iterrows():
        live, _ = state.live_features_for_row(row, meta["feature_columns"])
        assert live["txns_last_hour"] == int(row["txns_last_hour"])
        assert live["txns_last_30min"] == int(row["txns_last_30min"])

    state.reset()


def test_stream_replay_runs(prepared_small, tmp_path):
    pytest.importorskip("redis")
    try:
        StreamState("redis://localhost:6379/15")._redis.ping()
    except Exception:
        pytest.skip("Redis not available")

    meta = json.loads((prepared_small.parent / "meta.json").read_text())
    df = pd.read_csv(prepared_small)
    model, _ = train_model(df, feature_columns=meta["feature_columns"], label_col="isFraud")
    model.save(tmp_path / "m.joblib")

    results = replay_stream(
        model,
        prepared_small,
        limit=100,
        log_every=1000,
        redis_url="redis://localhost:6379/15",
    )
    assert results["n"] == 100
    assert results["evaluation"]["system"]["velocity_mode"] == "online_redis"

    StreamState("redis://localhost:6379/15").reset()
