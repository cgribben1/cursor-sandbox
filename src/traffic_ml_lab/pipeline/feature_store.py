from __future__ import annotations

import json
import sqlite3
import threading
from collections import Counter, deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from traffic_ml_lab.schemas import TrafficEvent, WindowFeatures
from traffic_ml_lab.simulator.traffic_generator import (
    ANOMALY_SCENARIOS,
    compute_endpoint_entropy,
)


class EventStore:
    """Thread-safe ring buffer + SQLite persistence for traffic events."""

    def __init__(
        self,
        db_path: Path | str = "data/events.db",
        buffer_size: int = 10_000,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._buffer: deque[TrafficEvent] = deque(maxlen=buffer_size)
        self._lock = threading.Lock()
        self._total_events = 0
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS events (
                    event_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    endpoint TEXT,
                    method TEXT,
                    status_code INTEGER,
                    latency_ms REAL,
                    user_id TEXT,
                    region TEXT,
                    session_id TEXT,
                    bytes_out INTEGER,
                    is_bot INTEGER,
                    scenario TEXT,
                    metadata TEXT
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_events_ts ON events(timestamp)"
            )

    def append(self, event: TrafficEvent) -> None:
        with self._lock:
            self._buffer.append(event)
            self._total_events += 1

        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO events
                (event_id, timestamp, endpoint, method, status_code, latency_ms,
                 user_id, region, session_id, bytes_out, is_bot, scenario, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.event_id,
                    event.timestamp.isoformat(),
                    event.endpoint,
                    event.method,
                    event.status_code,
                    event.latency_ms,
                    event.user_id,
                    event.region,
                    event.session_id,
                    event.bytes_out,
                    int(event.is_bot),
                    event.scenario.value,
                    json.dumps(event.metadata),
                ),
            )

    def recent(self, limit: int = 100) -> list[TrafficEvent]:
        with self._lock:
            items = list(self._buffer)[-limit:]
        return items

    def events_since(self, since: datetime) -> list[TrafficEvent]:
        with self._lock:
            return [e for e in self._buffer if e.timestamp >= since]

    def count_since(self, since: datetime) -> int:
        with self._lock:
            return sum(1 for e in self._buffer if e.timestamp >= since)

    @property
    def total_events(self) -> int:
        return self._total_events

    def load_training_rows(
        self, limit: int = 50_000
    ) -> list[dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM events ORDER BY timestamp DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]


class FeaturePipeline:
    """Sliding-window feature extraction from the event stream."""

    def __init__(self, window_seconds: int = 30) -> None:
        self.window_seconds = window_seconds

    def compute(
        self, events: list[TrafficEvent], window_end: datetime | None = None
    ) -> WindowFeatures | None:
        if not events:
            return None

        window_end = window_end or datetime.now(timezone.utc)
        window_start = window_end - timedelta(seconds=self.window_seconds)
        window_events = [e for e in events if window_start <= e.timestamp <= window_end]

        if len(window_events) < 3:
            return None

        latencies = sorted(e.latency_ms for e in window_events)
        n = len(latencies)
        errors = sum(1 for e in window_events if e.status_code >= 400)
        bots = sum(1 for e in window_events if e.is_bot)
        endpoints = [e.endpoint for e in window_events]
        top_endpoint = _top_endpoint(endpoints)
        scenarios = {e.scenario for e in window_events}
        label_scenario = max(
            window_events, key=lambda e: window_events.count(e)
        ).scenario

        duration = max(
            (window_end - window_start).total_seconds(), 1.0
        )

        return WindowFeatures(
            window_start=window_start,
            window_end=window_end,
            window_seconds=self.window_seconds,
            requests_per_second=round(len(window_events) / duration, 4),
            error_rate=round(errors / len(window_events), 4),
            p50_latency_ms=percentile(latencies, 50),
            p95_latency_ms=percentile(latencies, 95),
            p99_latency_ms=percentile(latencies, 99),
            unique_users=len({e.user_id for e in window_events}),
            unique_sessions=len({e.session_id for e in window_events}),
            bot_ratio=round(bots / len(window_events), 4),
            top_endpoint=top_endpoint,
            endpoint_entropy=compute_endpoint_entropy(endpoints),
            status_5xx_count=sum(1 for e in window_events if 500 <= e.status_code < 600),
            status_4xx_count=sum(1 for e in window_events if 400 <= e.status_code < 500),
            label_anomaly=bool(scenarios & ANOMALY_SCENARIOS),
            label_scenario=label_scenario,
        )


def percentile(sorted_values: list[float], p: float) -> float:
    if not sorted_values:
        return 0.0
    idx = int(len(sorted_values) * p / 100)
    idx = min(idx, len(sorted_values) - 1)
    return round(sorted_values[idx], 2)


def _top_endpoint(endpoints: list[str]) -> str:
    if not endpoints:
        return ""
    return Counter(endpoints).most_common(1)[0][0]
