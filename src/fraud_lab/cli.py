from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from fraud_lab.ieee import (
    DEFAULT_PREPARED,
    DEFAULT_RAW_DIR,
    download,
    load_meta,
    prepare,
    temporal_split,
)
from fraud_lab.model import SklearnFraudModel, replay, train_model


def cmd_download(args: argparse.Namespace) -> None:
    download(Path(args.output))


def cmd_prepare(args: argparse.Namespace) -> None:
    prepare(
        raw_dir=Path(args.input),
        output=Path(args.output),
        sample=args.sample,
        train_frac=args.train_frac,
    )


def cmd_train(args: argparse.Namespace) -> None:
    path = Path(args.input)
    if not path.exists():
        print(f"No data at {path}. Run: fraud-lab download && fraud-lab prepare")
        sys.exit(1)

    df = pd.read_csv(path)
    meta = load_meta(path)
    model, metrics = train_model(
        df,
        feature_columns=meta["feature_columns"],
        label_col=meta["label_col"],
        estimator=args.model,
        train_frac=args.train_frac,
        time_col=meta["time_col"],
    )

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(out)
    print(f"Saved model → {out}")
    for split_name, m in metrics.items():
        extra = f" (n={m['n']})" if "n" in m else ""
        print(
            f"  {split_name}: precision={m['precision']} "
            f"recall={m['recall']} f1={m['f1']}{extra}"
        )


def cmd_replay(args: argparse.Namespace) -> None:
    prepared = Path(args.input)
    model_path = Path(args.model)

    if not prepared.exists():
        print(f"No prepared data at {prepared}. Run: fraud-lab prepare")
        sys.exit(1)
    if not model_path.exists():
        print(f"No model at {model_path}. Run: fraud-lab train")
        sys.exit(1)

    meta = load_meta(prepared)
    df = pd.read_csv(prepared)
    _, replay_df = temporal_split(
        df, train_frac=args.train_frac, time_col=meta["time_col"]
    )

    model = SklearnFraudModel.load(model_path)
    print(
        f"Replaying {len(replay_df)} transactions "
        f"(after {meta['time_col']} split) at {args.rate or 'max'} txns/sec"
    )

    results = replay(
        model,
        replay_df,
        label_col=meta["label_col"],
        rate=args.rate,
        limit=args.limit,
        log_every=args.log_every,
    )

    print("\nReplay results:")
    print(f"  scored:    {results['n']}")
    print(f"  precision: {results['precision']}")
    print(f"  recall:    {results['recall']}")
    print(f"  f1:        {results['f1']}")
    print(f"  actions:   {results['actions']}")


def cmd_score(args: argparse.Namespace) -> None:
    model_path = Path(args.model)
    prepared = Path(args.input)

    if not model_path.exists():
        print(f"No model at {model_path}. Run: fraud-lab train")
        sys.exit(1)
    if not prepared.exists():
        print(f"No prepared data at {prepared}. Run: fraud-lab prepare")
        sys.exit(1)

    model = SklearnFraudModel.load(model_path)
    df = pd.read_csv(prepared)
    row = df.sample(1, random_state=args.seed).iloc[0]
    score = model.predict_row(row)
    actual = bool(row.get("isFraud", 0))
    amount = row.get("TransactionAmt", 0)
    print(f"Transaction {score.transaction_id}: ${amount:.2f} | fraud={actual}")
    print(
        f"  → P(fraud)={score.fraud_probability}  "
        f"action={score.action}  model={score.model_name}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="E-commerce fraud detection lab")
    sub = parser.add_subparsers(dest="command", required=True)

    dl = sub.add_parser("download", help="Download IEEE-CIS from Kaggle")
    dl.add_argument("-o", "--output", default=str(DEFAULT_RAW_DIR))
    dl.set_defaults(func=cmd_download)

    prep = sub.add_parser("prepare", help="Prepare IEEE-CIS data for training/replay")
    prep.add_argument("-i", "--input", default=str(DEFAULT_RAW_DIR))
    prep.add_argument("-o", "--output", default=str(DEFAULT_PREPARED))
    prep.add_argument("--sample", type=int, default=None, help="Use N rows for faster dev")
    prep.add_argument("--train-frac", type=float, default=0.7)
    prep.set_defaults(func=cmd_prepare)

    train = sub.add_parser("train", help="Train a fraud classifier")
    train.add_argument("-i", "--input", default=str(DEFAULT_PREPARED))
    train.add_argument("-o", "--output", default="models/fraud_model.joblib")
    train.add_argument("--model", choices=["logistic", "random_forest"], default="logistic")
    train.add_argument("--train-frac", type=float, default=0.7)
    train.set_defaults(func=cmd_train)

    rpl = sub.add_parser("replay", help="Score IEEE holdout data as fake real-time stream")
    rpl.add_argument("-i", "--input", default=str(DEFAULT_PREPARED))
    rpl.add_argument("-m", "--model", default="models/fraud_model.joblib")
    rpl.add_argument("--train-frac", type=float, default=0.7)
    rpl.add_argument("--rate", type=float, default=0.0, help="Txns/sec (0=max speed)")
    rpl.add_argument("--limit", type=int, default=None, help="Max rows to replay")
    rpl.add_argument("--log-every", type=int, default=500)
    rpl.set_defaults(func=cmd_replay)

    score = sub.add_parser("score", help="Score a sample transaction")
    score.add_argument("-i", "--input", default=str(DEFAULT_PREPARED))
    score.add_argument("-m", "--model", default="models/fraud_model.joblib")
    score.add_argument("--seed", type=int, default=7)
    score.set_defaults(func=cmd_score)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
