from __future__ import annotations

import numpy as np
import pandas as pd

# Seconds-based windows on TransactionDT
WINDOW_30MIN = 1800
WINDOW_1H = 3600
WINDOW_24H = 86400

IEEE_REFERENCE_TS = pd.Timestamp("2017-11-30 00:00:00", tz="UTC")

ENGINEERED_COLUMNS = [
    "txns_last_30min",
    "txns_last_hour",
    "txns_last_day",
    "email_mismatch",
    "amt_vs_card_mean",
    "is_night",
]

# Computed live from the event stream — never stored in SQL / offline Redis.
STREAMING_FEATURE_COLUMNS = [
    "txns_last_30min",
    "txns_last_hour",
    "txns_last_day",
    "amt_vs_card_mean",
]


def offline_feature_columns(feature_columns: list[str]) -> list[str]:
    return [c for c in feature_columns if c not in STREAMING_FEATURE_COLUMNS]


def streaming_feature_columns(feature_columns: list[str]) -> list[str]:
    return [c for c in feature_columns if c in STREAMING_FEATURE_COLUMNS]


def _velocity_for_card(group: pd.DataFrame, time_col: str) -> pd.DataFrame:
    group = group.sort_values(time_col)
    dts = group[time_col].to_numpy()
    n = len(dts)
    counts_30m = np.zeros(n, dtype=np.int32)
    counts_1h = np.zeros(n, dtype=np.int32)
    counts_24h = np.zeros(n, dtype=np.int32)

    for i, t in enumerate(dts):
        prior = dts[: i + 1]
        counts_30m[i] = int(np.sum((prior > t - WINDOW_30MIN) & (prior <= t)))
        counts_1h[i] = int(np.sum((prior > t - WINDOW_1H) & (prior <= t)))
        counts_24h[i] = int(np.sum((prior > t - WINDOW_24H) & (prior <= t)))

    group["txns_last_30min"] = counts_30m
    group["txns_last_hour"] = counts_1h
    group["txns_last_day"] = counts_24h
    return group


def _amt_vs_card_mean(group: pd.DataFrame) -> pd.DataFrame:
    group = group.sort_values("TransactionDT")
    amounts = group["TransactionAmt"].to_numpy(dtype=float)
    prior_mean = pd.Series(amounts).shift(1).expanding().mean().to_numpy()
    prior_mean = np.where(np.isnan(prior_mean), amounts, prior_mean)
    prior_mean = np.maximum(prior_mean, 1.0)
    group["amt_vs_card_mean"] = (amounts / prior_mean).round(4)
    return group


def engineer_features(df: pd.DataFrame, time_col: str = "TransactionDT") -> pd.DataFrame:
    """Add velocity and derived fraud features (point-in-time safe per card)."""
    out = df.copy()

    if "P_emaildomain" in out.columns and "R_emaildomain" in out.columns:
        out["email_mismatch"] = (out["P_emaildomain"] != out["R_emaildomain"]).astype(int)
    else:
        out["email_mismatch"] = 0

    if "hour" in out.columns:
        out["is_night"] = (out["hour"] < 6).astype(int)
    else:
        out["is_night"] = ((out[time_col] % 86400) // 3600 < 6).astype(int)

    out = out.groupby("card1", group_keys=False).apply(
        lambda g: _amt_vs_card_mean(_velocity_for_card(g, time_col)),
    )

    out["event_timestamp"] = IEEE_REFERENCE_TS + pd.to_timedelta(out[time_col], unit="s")
    return out.sort_values(time_col).reset_index(drop=True)
