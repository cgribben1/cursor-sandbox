from __future__ import annotations

import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from fraud_lab.ieee import temporal_split, load_meta
from fraud_lab.metrics import (
    CostConfig,
    ThresholdConfig,
    actions_from_probs,
    build_evaluation_bundle,
)
from fraud_lab.model import SklearnFraudModel


def replay_api(
    *,
    api_url: str,
    prepared_path: Path,
    model: SklearnFraudModel | None = None,
    train_frac: float = 0.7,
    limit: int | None = None,
    log_every: int = 500,
    costs: CostConfig | None = None,
    timeout: float = 30.0,
) -> dict:
    """Replay holdout transactions through a live scoring API."""
    meta = load_meta(prepared_path)
    df = pd.read_csv(prepared_path)
    _, holdout = temporal_split(df, train_frac=train_frac, time_col=meta["time_col"])
    rows = holdout.head(limit) if limit else holdout

    txn_ids = rows["TransactionID"].astype(int).tolist()
    y_true = rows[meta["label_col"]].to_numpy()
    amounts = rows["TransactionAmt"].to_numpy() if "TransactionAmt" in rows.columns else np.zeros(len(rows))

    probs: list[float] = []
    fetch_latencies: list[float] = []
    predict_latencies: list[float] = []
    total_latencies: list[float] = []
    errors = 0

    start = time.perf_counter()
    with httpx.Client(base_url=api_url.rstrip("/"), timeout=timeout) as client:
        health = client.get("/health")
        health.raise_for_status()
        feature_source = health.json().get("feature_source", "unknown")
        print(f"API healthy — feature_source={feature_source}")

        for i, txn_id in enumerate(txn_ids, 1):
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
                    f"fetch={fetch_latencies[-1]:.2f}ms "
                    f"predict={predict_latencies[-1]:.2f}ms "
                    f"total={total_latencies[-1]:.2f}ms"
                )

    wall_clock = time.perf_counter() - start
    probs_arr = np.array(probs)
    thresholds = model.thresholds if model else ThresholdConfig()

    actions = actions_from_probs(probs_arr, thresholds)
    bundle = build_evaluation_bundle(
        y_true,
        probs_arr,
        amounts,
        label="api_replay",
        costs=costs,
        thresholds=thresholds,
        wall_clock_seconds=wall_clock,
        latency_ms=total_latencies,
        mode=f"api_{feature_source}",
    )

    fetch_arr = np.array(fetch_latencies)
    predict_arr = np.array(predict_latencies)
    bundle["system"].update({
        "feature_source": feature_source,
        "api_url": api_url,
        "error_count": errors,
        "error_rate": round(errors / len(txn_ids), 6) if txn_ids else 0.0,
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
