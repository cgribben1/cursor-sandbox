from __future__ import annotations

import json
import time
from dataclasses import dataclass

import pandas as pd
import redis

from fraud_lab.feast_engineering import WINDOW_1H, WINDOW_24H, WINDOW_30MIN

STREAM_KEY_PREFIX = "stream"
STREAM_TXN_PREFIX = "stream:txn:"
STREAM_REDIS_DB = 1


@dataclass
class VelocityCounts:
    txns_last_30min: int
    txns_last_hour: int
    txns_last_day: int


def _stream_redis_url(redis_url: str, db: int) -> str:
    if "/" in redis_url.rsplit(":", 1)[-1]:
        return redis_url.rsplit("/", 1)[0] + f"/{db}"
    return f"{redis_url}/{db}"


class StreamState:
    """Incremental online feature state backed by Redis sorted sets."""

    def __init__(self, redis_url: str = "redis://localhost:6379/0") -> None:
        self._redis_url = redis_url
        self._redis = redis.Redis.from_url(
            _stream_redis_url(redis_url, STREAM_REDIS_DB),
            decode_responses=True,
        )

    @property
    def stream_redis(self) -> redis.Redis:
        return self._redis

    def reset(self) -> None:
        self._redis.flushdb()

    def _events_key(self, card1: int) -> str:
        return f"{STREAM_KEY_PREFIX}:card:{card1}:events"

    def _amt_sum_key(self, card1: int) -> str:
        return f"{STREAM_KEY_PREFIX}:card:{card1}:amt_sum"

    def _amt_count_key(self, card1: int) -> str:
        return f"{STREAM_KEY_PREFIX}:card:{card1}:amt_count"

    def append_event(self, card1: int, transaction_dt: int, transaction_id: int) -> None:
        """Add transaction to card timeline (visible to velocity windows)."""
        self._redis.zadd(
            self._events_key(card1),
            {str(transaction_id): float(transaction_dt)},
        )

    def velocity(self, card1: int, transaction_dt: int) -> VelocityCounts:
        key = self._events_key(card1)
        return VelocityCounts(
            txns_last_30min=int(
                self._redis.zcount(key, transaction_dt - WINDOW_30MIN, transaction_dt)
            ),
            txns_last_hour=int(
                self._redis.zcount(key, transaction_dt - WINDOW_1H, transaction_dt)
            ),
            txns_last_day=int(
                self._redis.zcount(key, transaction_dt - WINDOW_24H, transaction_dt)
            ),
        )

    def amt_vs_card_mean(self, card1: int, amount: float) -> float:
        """Ratio vs mean of *prior* card amounts (matches batch shift(1) logic)."""
        count = int(self._redis.get(self._amt_count_key(card1)) or 0)
        if count == 0:
            return 1.0
        total = float(self._redis.get(self._amt_sum_key(card1)) or 0)
        prior_mean = max(total / count, 1.0)
        return round(amount / prior_mean, 4)

    def update_amount_stats(self, card1: int, amount: float) -> None:
        self._redis.incr(self._amt_count_key(card1))
        self._redis.incrbyfloat(self._amt_sum_key(card1), amount)

    def process_event(
        self,
        *,
        card1: int,
        transaction_dt: int,
        transaction_id: int,
        amount: float,
        store: bool = True,
    ) -> dict[str, float | int]:
        """
        Consume one checkout event: compute streaming features, update state,
        optionally persist per-txn features for the hybrid API.
        """
        amt_ratio = self.amt_vs_card_mean(card1, amount)
        self.append_event(card1, transaction_dt, transaction_id)
        vel = self.velocity(card1, transaction_dt)
        self.update_amount_stats(card1, amount)

        streaming = {
            "txns_last_30min": vel.txns_last_30min,
            "txns_last_hour": vel.txns_last_hour,
            "txns_last_day": vel.txns_last_day,
            "amt_vs_card_mean": amt_ratio,
        }
        if store:
            self._redis.set(
                f"{STREAM_TXN_PREFIX}{transaction_id}",
                json.dumps(streaming),
            )
        return streaming

    def wait_for_streaming_features(
        self,
        transaction_id: int,
        *,
        timeout_s: float = 5.0,
        poll_interval_s: float = 0.01,
    ) -> bool:
        deadline = time.perf_counter() + timeout_s
        key = f"{STREAM_TXN_PREFIX}{transaction_id}"
        while time.perf_counter() < deadline:
            if self._redis.exists(key):
                return True
            time.sleep(poll_interval_s)
        return False

    def warm_from_dataframe(
        self,
        df: pd.DataFrame,
        *,
        time_col: str = "TransactionDT",
    ) -> int:
        """Replay historical rows in time order to build state (train period)."""
        ordered = df.sort_values(time_col)
        n = 0
        for row in ordered.itertuples(index=False):
            card1 = int(row.card1)
            dt = int(getattr(row, time_col))
            txn_id = int(row.TransactionID)
            amount = float(row.TransactionAmt)
            self.append_event(card1, dt, txn_id)
            self.update_amount_stats(card1, amount)
            n += 1
        return n

    def live_features_for_row(
        self,
        row: pd.Series,
        feature_columns: list[str],
        *,
        time_col: str = "TransactionDT",
    ) -> tuple[dict[str, float | int], float]:
        """Compute online velocity + amt ratio; static cols come from the event payload."""
        start = time.perf_counter()
        card1 = int(row["card1"])
        dt = int(row[time_col])
        txn_id = int(row["TransactionID"])
        amount = float(row["TransactionAmt"])

        streaming = self.process_event(
            card1=card1,
            transaction_dt=dt,
            transaction_id=txn_id,
            amount=amount,
            store=True,
        )

        features = {col: row[col] for col in feature_columns if col in row.index}
        features.update(streaming)

        fetch_ms = (time.perf_counter() - start) * 1000
        return features, fetch_ms
