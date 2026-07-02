from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from feast import FeatureStore

from fraud_lab.feast_engineering import ENGINEERED_COLUMNS, IEEE_REFERENCE_TS

FEATURE_REPO = Path(__file__).resolve().parents[2] / "feature_repo"
FEAST_PARQUET = Path(__file__).resolve().parents[2] / "data/feast/fraud_features.parquet"
FEAST_META = Path(__file__).resolve().parents[2] / "data/feast/meta.json"


def feast_feature_columns() -> list[str]:
    if FEAST_META.exists():
        return json.loads(FEAST_META.read_text())["feature_columns"]
    from feature_repo.fraud_features import FEATURE_NAMES

    return [c for c in FEATURE_NAMES if c not in {"TransactionDT"}]


def export_feast_parquet(
    prepared_path: Path,
    output: Path = FEAST_PARQUET,
) -> Path:
    """Export prepared CSV to Feast parquet with event_timestamp."""
    df = pd.read_csv(prepared_path)
    if "event_timestamp" not in df.columns:
        df["event_timestamp"] = IEEE_REFERENCE_TS + pd.to_timedelta(
            df["TransactionDT"], unit="s"
        )
    df["event_timestamp"] = pd.to_datetime(df["event_timestamp"], utc=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    df["transaction_id"] = df["TransactionID"].astype("int64")
    df.to_parquet(output, index=False)

    meta = {
        "feature_columns": [
            c
            for c in df.columns
            if c
            not in {
                "TransactionID",
                "transaction_id",
                "event_timestamp",
                "isFraud",
                "TransactionDT",
            }
        ],
        "engineered_columns": ENGINEERED_COLUMNS,
        "n_rows": len(df),
        "parquet_path": str(output),
    }
    FEAST_META.parent.mkdir(parents=True, exist_ok=True)
    FEAST_META.write_text(json.dumps(meta, indent=2))
    return output


def apply_feast(repo_path: Path = FEATURE_REPO) -> None:
    import shutil

    feast_bin = shutil.which("feast") or "feast"
    subprocess.run(
        [feast_bin, "apply"],
        cwd=repo_path,
        check=True,
    )


def materialize_feast(
    repo_path: Path = FEATURE_REPO,
    end: datetime | None = None,
) -> None:
    store = FeatureStore(repo_path=str(repo_path))
    end = end or datetime.now(timezone.utc)
    start = IEEE_REFERENCE_TS.to_pydatetime().replace(tzinfo=timezone.utc)
    store.materialize(start, end)


def fetch_features_feast(
    transaction_id: int,
    feature_columns: list[str],
    repo_path: Path = FEATURE_REPO,
) -> tuple[dict[str, float | int], float]:
    import time

    store = FeatureStore(repo_path=str(repo_path))
    feature_refs = [
        f"fraud_transaction_features:{col}"
        for col in feature_columns
        if col not in {"TransactionID", "transaction_id", "event_timestamp"}
    ]

    start = time.perf_counter()
    response = store.get_online_features(
        features=feature_refs,
        entity_rows=[{"transaction_id": int(transaction_id)}],
    ).to_dict()
    fetch_ms = (time.perf_counter() - start) * 1000

    features: dict[str, float | int] = {}
    for col in feature_columns:
        val = None
        if col in response and response[col]:
            val = response[col][0]
        else:
            prefixed = f"fraud_transaction_features:{col}"
            if prefixed in response and response[prefixed]:
                val = response[prefixed][0]
        if val is not None and not (isinstance(val, float) and pd.isna(val)):
            features[col] = val

    return features, fetch_ms
