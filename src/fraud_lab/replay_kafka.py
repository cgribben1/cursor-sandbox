from __future__ import annotations

import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from fraud_lab.feast_engineering import offline_feature_columns
from fraud_lab.feature_store import warm_redis
from fraud_lab.ieee import load_meta, temporal_split
from fraud_lab.kafka_events import (
    DEFAULT_TOPIC,
    EventBus,
    TransactionEvent,
    create_event_bus,
    start_consumer_thread,
)
from fraud_lab.metrics import CostConfig, ThresholdConfig, actions_from_probs, build_evaluation_bundle
from fraud_lab.model import SklearnFraudModel
from fraud_lab.storage import seed_database
from fraud_lab.stream_state import StreamState


def warm_stream_and_offline(
    prepared_path: Path,
    *,
    db_path: Path,
    redis_url: str,
    train_frac: float = 0.7,
    holdout_only: bool = False,
) -> tuple[StreamState, pd.DataFrame, dict]:
    """Warm train-period stream state and preload offline features to Redis DB 0."""
    meta = load_meta(prepared_path)
    df = pd.read_csv(prepared_path)
    train_df, holdout = temporal_split(
        df, train_frac=train_frac, time_col=meta["time_col"]
    )

    seed_database(
        prepared_path,
        db_path,
        holdout_only=holdout_only,
        train_frac=train_frac,
    )
    warm_redis(db_path, redis_url)

    state = StreamState(redis_url=redis_url)
    state.reset()
    warmed = state.warm_from_dataframe(train_df, time_col=meta["time_col"])
    return state, holdout.sort_values(meta["time_col"]), {
        "train_rows_warmed": warmed,
        "offline_feature_columns": offline_feature_columns(meta["feature_columns"]),
    }


def replay_kafka(
    *,
    bus: EventBus,
    stream_state: StreamState,
    api_url: str,
    prepared_path: Path,
    model: SklearnFraudModel | None = None,
    train_frac: float = 0.7,
    limit: int | None = None,
    log_every: int = 500,
    costs: CostConfig | None = None,
    topic: str = DEFAULT_TOPIC,
    rate: float = 0.0,
    stream_wait_timeout_s: float = 5.0,
    timeout: float = 30.0,
) -> dict:
    """
    Publish holdout events to Kafka, wait for consumer to write streaming features,
    then score via hybrid API.
    """
    meta = load_meta(prepared_path)
    df = pd.read_csv(prepared_path)
    _, holdout = temporal_split(df, train_frac=train_frac, time_col=meta["time_col"])
    rows = holdout.sort_values(meta["time_col"])
    if limit:
        rows = rows.head(limit)

    txn_ids = rows["TransactionID"].astype(int).tolist()
    y_true = rows[meta["label_col"]].to_numpy()
    amounts = (
        rows["TransactionAmt"].to_numpy()
        if "TransactionAmt" in rows.columns
        else np.zeros(len(rows))
    )

    probs: list[float] = []
    fetch_latencies: list[float] = []
    predict_latencies: list[float] = []
    total_latencies: list[float] = []
    errors = 0
    consumer_lag_ms: list[float] = []

    start = time.perf_counter()
    with httpx.Client(base_url=api_url.rstrip("/"), timeout=timeout) as client:
        health = client.get("/health")
        health.raise_for_status()
        feature_source = health.json().get("feature_source", "unknown")
        print(f"API healthy — feature_source={feature_source}")

        for i, (_, row) in enumerate(rows.iterrows(), 1):
            txn_id = int(row["TransactionID"])
            published_at = time.perf_counter()
            bus.publish(topic, TransactionEvent.from_row(row))

            if not stream_state.wait_for_streaming_features(
                txn_id, timeout_s=stream_wait_timeout_s
            ):
                errors += 1
                probs.append(0.0)
                fetch_latencies.append(0.0)
                predict_latencies.append(0.0)
                total_latencies.append(0.0)
                consumer_lag_ms.append(0.0)
                continue

            consumer_lag_ms.append((time.perf_counter() - published_at) * 1000)

            try:
                resp = client.post("/score", json={"transaction_id": txn_id})
                resp.raise_for_status()
                data = resp.json()
                probs.append(float(data["fraud_probability"]))
                fetch_latencies.append(float(data["fetch_latency_ms"]))
                predict_latencies.append(float(data["predict_latency_ms"]))
                total_latencies.append(float(data["total_latency_ms"]))
            except httpx.HTTPError:
                errors += 1
                probs.append(0.0)
                fetch_latencies.append(0.0)
                predict_latencies.append(0.0)
                total_latencies.append(0.0)

            if log_every and i % log_every == 0:
                print(
                    f"  [{i}/{len(txn_ids)}] "
                    f"consumer_lag={consumer_lag_ms[-1]:.1f}ms "
                    f"fetch={fetch_latencies[-1]:.2f}ms "
                    f"total={total_latencies[-1]:.2f}ms"
                )
            if rate > 0:
                time.sleep(1.0 / rate)

    wall_clock = time.perf_counter() - start
    probs_arr = np.array(probs)
    thresholds = model.thresholds if model else ThresholdConfig()

    bundle = build_evaluation_bundle(
        y_true,
        probs_arr,
        amounts,
        label="kafka_replay",
        costs=costs,
        thresholds=thresholds,
        wall_clock_seconds=wall_clock,
        latency_ms=total_latencies,
        mode="api_hybrid",
    )

    fetch_arr = np.array(fetch_latencies)
    predict_arr = np.array(predict_latencies)
    lag_arr = np.array(consumer_lag_ms)
    bundle["system"].update({
        "feature_source": "hybrid",
        "api_url": api_url,
        "kafka_topic": topic,
        "error_count": errors,
        "error_rate": round(errors / len(txn_ids), 6) if txn_ids else 0.0,
        "consumer_lag_ms": {
            "p50": round(float(np.percentile(lag_arr, 50)), 3) if len(lag_arr) else 0,
            "p95": round(float(np.percentile(lag_arr, 95)), 3) if len(lag_arr) else 0,
            "mean": round(float(lag_arr.mean()), 3) if len(lag_arr) else 0,
        },
        "fetch_latency_ms": {
            "p50": round(float(np.percentile(fetch_arr, 50)), 3),
            "p95": round(float(np.percentile(fetch_arr, 95)), 3),
            "p99": round(float(np.percentile(fetch_arr, 99)), 3),
            "mean": round(float(fetch_arr.mean()), 3),
        },
        "predict_latency_ms": {
            "p50": round(float(np.percentile(predict_arr, 50)), 3),
            "p95": round(float(np.percentile(predict_arr, 95)), 3),
            "p99": round(float(np.percentile(predict_arr, 99)), 3),
            "mean": round(float(predict_arr.mean()), 3),
        },
    })

    return {
        "n": len(txn_ids),
        "precision": bundle["model"]["precision"],
        "recall": bundle["model"]["recall"],
        "f1": bundle["model"]["f1"],
        "fraud_rate": bundle["model"]["fraud_rate"],
        "actions": bundle["prediction_distribution"]["actions"],
        "evaluation": bundle,
    }


def run_kafka_replay_session(
    *,
    prepared_path: Path,
    model: SklearnFraudModel,
    db_path: Path,
    redis_url: str,
    api_url: str,
    train_frac: float = 0.7,
    limit: int | None = None,
    log_every: int = 500,
    costs: CostConfig | None = None,
    rate: float = 0.0,
    use_memory_bus: bool = False,
    kafka_bootstrap: str = "localhost:19092",
    holdout_only: bool = True,
) -> dict:
    """Full hybrid session: warm → consumer → API replay via Kafka."""
    stream_state, _, warm_info = warm_stream_and_offline(
        prepared_path,
        db_path=db_path,
        redis_url=redis_url,
        train_frac=train_frac,
        holdout_only=holdout_only,
    )
    print(
        f"Offline Redis warmed; stream state from {warm_info['train_rows_warmed']} train rows"
    )

    bus = create_event_bus(kafka_bootstrap, use_memory=use_memory_bus)
    stop_event = __import__("threading").Event()
    start_consumer_thread(bus, stream_state, stop_event=stop_event)
    time.sleep(0.1)

    try:
        return replay_kafka(
            bus=bus,
            stream_state=stream_state,
            api_url=api_url,
            prepared_path=prepared_path,
            model=model,
            train_frac=train_frac,
            limit=limit,
            log_every=log_every,
            costs=costs,
            rate=rate,
        )
    finally:
        stop_event.set()
