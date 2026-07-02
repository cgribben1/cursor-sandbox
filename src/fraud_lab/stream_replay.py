from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from fraud_lab.feast_engineering import ENGINEERED_COLUMNS
from fraud_lab.ieee import load_meta, temporal_split
from fraud_lab.metrics import CostConfig, ThresholdConfig, build_evaluation_bundle
from fraud_lab.model import SklearnFraudModel
from fraud_lab.stream_state import StreamState


def replay_stream(
    model: SklearnFraudModel,
    prepared_path: Path,
    *,
    train_frac: float = 0.7,
    limit: int | None = None,
    log_every: int = 500,
    costs: CostConfig | None = None,
    redis_url: str = "redis://localhost:6379/0",
    rate: float = 0.0,
) -> dict:
    """
    Kafka-like replay: warm Redis from train period, then score holdout one-by-one
    with velocity computed incrementally (no pre-materialized features).
    """
    meta = load_meta(prepared_path)
    time_col = meta["time_col"]
    label_col = meta["label_col"]
    feature_columns = meta["feature_columns"]

    df = pd.read_csv(prepared_path)
    train_df, holdout = temporal_split(df, train_frac=train_frac, time_col=time_col)
    holdout = holdout.sort_values(time_col)
    if limit:
        holdout = holdout.head(limit)

    state = StreamState(redis_url=redis_url)
    state.reset()
    warmed = state.warm_from_dataframe(train_df, time_col=time_col)
    print(
        f"Stream state warmed from {warmed} train rows; "
        f"replaying {len(holdout)} holdout events (online velocity)"
    )

    y_true: list[int] = []
    probs: list[float] = []
    amounts: list[float] = []
    fetch_latencies: list[float] = []
    predict_latencies: list[float] = []

    start = time.perf_counter()
    for i, (_, row) in enumerate(holdout.iterrows(), 1):
        live_features, fetch_ms = state.live_features_for_row(
            row, feature_columns, time_col=time_col
        )
        fetch_latencies.append(fetch_ms)

        t0 = time.perf_counter()
        score = model.predict_row(pd.Series(live_features))
        predict_latencies.append((time.perf_counter() - t0) * 1000)

        y_true.append(int(row[label_col]))
        probs.append(score.fraud_probability)
        amounts.append(float(row.get("TransactionAmt", 0)))

        if log_every and i % log_every == 0:
            print(
                f"  [{i}/{len(holdout)}] "
                f"txns_1h={live_features['txns_last_hour']} "
                f"P(fraud)={score.fraud_probability:.3f} "
                f"action={score.action} actual={int(row[label_col])}"
            )
        if rate > 0:
            time.sleep(1.0 / rate)

    wall_clock = time.perf_counter() - start
    probs_arr = np.array(probs)
    amounts_arr = np.array(amounts)
    y_arr = np.array(y_true)

    bundle = build_evaluation_bundle(
        y_arr,
        probs_arr,
        amounts_arr,
        label="stream_replay",
        costs=costs,
        thresholds=model.thresholds,
        wall_clock_seconds=wall_clock,
        latency_ms=[f + p for f, p in zip(fetch_latencies, predict_latencies)],
        mode="stream",
    )
    bundle["system"].update({
        "feature_source": "stream",
        "train_rows_warmed": warmed,
        "velocity_mode": "online_redis",
        "engineered_online": ENGINEERED_COLUMNS,
        "fetch_latency_ms": {
            "p50": round(float(np.percentile(fetch_latencies, 50)), 3),
            "p95": round(float(np.percentile(fetch_latencies, 95)), 3),
            "p99": round(float(np.percentile(fetch_latencies, 99)), 3),
            "mean": round(float(np.mean(fetch_latencies)), 3),
        },
        "predict_latency_ms": {
            "p50": round(float(np.percentile(predict_latencies, 50)), 3),
            "p95": round(float(np.percentile(predict_latencies, 95)), 3),
            "p99": round(float(np.percentile(predict_latencies, 99)), 3),
            "mean": round(float(np.mean(predict_latencies)), 3),
        },
    })

    return {
        "n": len(holdout),
        "precision": bundle["model"]["precision"],
        "recall": bundle["model"]["recall"],
        "f1": bundle["model"]["f1"],
        "fraud_rate": bundle["model"]["fraud_rate"],
        "actions": bundle["prediction_distribution"]["actions"],
        "evaluation": bundle,
    }
