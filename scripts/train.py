#!/usr/bin/env python3
"""Train Isolation Forest on collected feature windows."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from traffic_ml_lab.ml.models import FEATURE_COLUMNS, IsolationForestModel
from traffic_ml_lab.pipeline.feature_store import EventStore, FeaturePipeline
from traffic_ml_lab.schemas import ScenarioName, TrafficEvent

DATA_DB = Path("data/training_events.db")
EVENTS_DB = Path("data/events.db")
MODELS_DIR = Path("models")


def load_events_from_db(db_path: Path) -> list[TrafficEvent]:
    store = EventStore(db_path=db_path)
    rows = store.load_training_rows()
    events = []
    for row in reversed(rows):
        events.append(
            TrafficEvent(
                event_id=row["event_id"],
                timestamp=datetime.fromisoformat(row["timestamp"]),
                endpoint=row["endpoint"],
                method=row["method"],
                status_code=row["status_code"],
                latency_ms=row["latency_ms"],
                user_id=row["user_id"],
                region=row["region"],
                session_id=row["session_id"],
                bytes_out=row["bytes_out"],
                is_bot=bool(row["is_bot"]),
                scenario=ScenarioName(row["scenario"]),
            )
        )
    return events


def build_feature_matrix(events: list[TrafficEvent], window_seconds: int = 30) -> tuple[np.ndarray, list[bool]]:
    pipeline = FeaturePipeline(window_seconds=window_seconds)
    if not events:
        return np.empty((0, len(FEATURE_COLUMNS))), []

    start = events[0].timestamp
    end = events[-1].timestamp
    X_rows: list[list[float]] = []
    labels: list[bool] = []

    t = start + timedelta(seconds=window_seconds)
    while t <= end:
        window_events = [e for e in events if e.timestamp <= t][-5000:]
        features = pipeline.compute(window_events, window_end=t)
        if features:
            X_rows.append([getattr(features, col) for col in FEATURE_COLUMNS])
            labels.append(features.label_anomaly)
        t += timedelta(seconds=5)

    return np.array(X_rows, dtype=np.float64), labels


def main() -> None:
    db = DATA_DB if DATA_DB.exists() else EVENTS_DB
    if not db.exists():
        print("No data found. Run: python scripts/generate_data.py")
        return

    print(f"Loading events from {db}")
    events = load_events_from_db(db)
    print(f"  {len(events)} events")

    X, labels = build_feature_matrix(events)
    if len(X) < 20:
        print("Not enough feature windows — let the simulator run longer or generate more data.")
        return

    print(f"  {len(X)} feature windows ({sum(labels)} anomalous)")

    model = IsolationForestModel(contamination=max(0.05, sum(labels) / len(labels)))
    model.fit(X)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out = MODELS_DIR / "isolation_forest.joblib"
    model.save(out)
    print(f"Saved model to {out}")
    print("Reload in running server: POST /api/model/reload")


if __name__ == "__main__":
    main()
