from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fraud_lab.feast_engineering import ENGINEERED_COLUMNS, engineer_features

IEEE_COMPETITION = "ieee-fraud-detection"
DEFAULT_RAW_DIR = Path("data/ieee/raw")
DEFAULT_PREPARED = Path("data/ieee/prepared.csv")
DEFAULT_META = Path("data/ieee/meta.json")

# Columns we keep from the raw IEEE-CIS files
TXN_COLS = [
    "TransactionID",
    "TransactionDT",
    "TransactionAmt",
    "ProductCD",
    "card1",
    "card2",
    "card3",
    "card5",
    "addr1",
    "dist1",
    "P_emaildomain",
    "R_emaildomain",
    "C1",
    "C2",
    "C3",
    "C4",
    "C5",
    "C13",
    "C14",
    "D1",
    "D2",
    "D3",
    "D4",
    "D15",
    "isFraud",
]
ID_COLS = [
    "TransactionID",
    "id_01",
    "id_02",
    "id_03",
    "id_04",
    "id_05",
    "id_12",
    "id_13",
    "id_14",
    "id_15",
    "id_16",
    "id_17",
    "id_18",
    "DeviceType",
    "DeviceInfo",
]

CAT_COLS = ["ProductCD", "P_emaildomain", "R_emaildomain", "DeviceType", "DeviceInfo"]
LABEL_COL = "isFraud"
TIME_COL = "TransactionDT"
ID_COL = "TransactionID"


def download(raw_dir: Path = DEFAULT_RAW_DIR) -> Path:
    """Download IEEE-CIS from Kaggle. Requires ~/.kaggle/kaggle.json."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "kaggle",
                "competitions",
                "download",
                "-c",
                IEEE_COMPETITION,
                "-p",
                str(raw_dir),
            ],
            check=True,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "Kaggle CLI not installed. Run: pip install kaggle\n"
            "Then place API credentials at ~/.kaggle/kaggle.json"
        ) from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            "Kaggle download failed. Check your API key and competition access."
        ) from exc

    zip_path = raw_dir / f"{IEEE_COMPETITION}.zip"
    if zip_path.exists():
        import zipfile

        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(raw_dir)
        print(f"Extracted → {raw_dir}")
    return raw_dir


def _read_raw(raw_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    txn_path = raw_dir / "train_transaction.csv"
    id_path = raw_dir / "train_identity.csv"
    if not txn_path.exists():
        raise FileNotFoundError(
            f"Missing {txn_path}. Run: fraud-lab download\n"
            "Or place train_transaction.csv and train_identity.csv in data/ieee/raw/"
        )
    txn = pd.read_csv(txn_path, usecols=lambda c: c in TXN_COLS)
    identity = pd.read_csv(id_path, usecols=lambda c: c in ID_COLS) if id_path.exists() else None
    return txn, identity


def prepare(
    raw_dir: Path = DEFAULT_RAW_DIR,
    output: Path = DEFAULT_PREPARED,
    sample: int | None = None,
    train_frac: float = 0.7,
) -> pd.DataFrame:
    """Join, clean, feature-engineer, and save prepared IEEE-CIS data."""
    txn, identity = _read_raw(raw_dir)

    if sample and sample < len(txn):
        # Stratified sample keeps fraud rate representative
        fraud = txn[txn[LABEL_COL] == 1].sample(
            n=min(int(sample * txn[LABEL_COL].mean()), txn[LABEL_COL].sum()),
            random_state=42,
        )
        legit = txn[txn[LABEL_COL] == 0].sample(
            n=sample - len(fraud), random_state=42
        )
        txn = pd.concat([fraud, legit]).sort_values(TIME_COL).reset_index(drop=True)

    if identity is not None:
        df = txn.merge(identity, on=ID_COL, how="left")
    else:
        df = txn.copy()

    df["has_identity"] = df["id_01"].notna().astype(int) if "id_01" in df.columns else 0
    df["log_amount"] = np.log1p(df["TransactionAmt"])
    df["hour"] = (df[TIME_COL] % 86400) // 3600

    for col in CAT_COLS:
        if col in df.columns:
            df[col] = df[col].astype("category").cat.codes

    numeric_cols = [
        c
        for c in df.columns
        if c not in {ID_COL, LABEL_COL, TIME_COL}
        and df[c].dtype in ("int64", "float64", "int32", "float32", "uint8", "int8")
    ]
    for col in numeric_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(-1)

    df = engineer_features(df, time_col=TIME_COL)

    numeric_cols = [
        c
        for c in df.columns
        if c not in {ID_COL, LABEL_COL, TIME_COL, "event_timestamp"}
        and df[c].dtype in ("int64", "float64", "int32", "float32", "uint8", "int8")
    ]
    for col in numeric_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(-1)

    # Sort by time — critical for temporal split / replay
    df = df.sort_values(TIME_COL).reset_index(drop=True)

    feature_cols = [c for c in numeric_cols if c != LABEL_COL]
    meta = {
        "feature_columns": feature_cols,
        "engineered_columns": ENGINEERED_COLUMNS,
        "train_frac": train_frac,
        "split_dt": int(df[TIME_COL].quantile(train_frac)),
        "n_rows": len(df),
        "fraud_rate": round(df[LABEL_COL].mean(), 4),
        "time_col": TIME_COL,
        "label_col": LABEL_COL,
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    meta_path = output.parent / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2))

    print(f"Prepared {len(df)} rows ({df[LABEL_COL].sum()} fraud) → {output}")
    print(f"  features: {len(feature_cols)} ({len(ENGINEERED_COLUMNS)} engineered)")
    print(f"  temporal split at {TIME_COL}={meta['split_dt']}")
    return df


def load_meta(prepared_path: Path = DEFAULT_PREPARED) -> dict:
    meta_path = prepared_path.parent / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"No meta at {meta_path}. Run: fraud-lab prepare")
    return json.loads(meta_path.read_text())


def temporal_split(
    df: pd.DataFrame,
    train_frac: float = 0.7,
    time_col: str = TIME_COL,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cutoff = df[time_col].quantile(train_frac)
    train = df[df[time_col] <= cutoff].copy()
    test = df[df[time_col] > cutoff].copy()
    return train, test


def feature_matrix(df: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    missing = [c for c in feature_columns if c not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing[:5]}")
    return df[feature_columns]
