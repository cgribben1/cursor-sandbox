from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from fraud_lab.features import transactions_to_dataframe
from fraud_lab.ieee import (
    DEFAULT_PREPARED,
    DEFAULT_RAW_DIR,
    download,
    load_meta,
    prepare,
    temporal_split,
)
from fraud_lab.model import (
    RuleBasedModel,
    SklearnFraudModel,
    replay,
    train_model,
    train_simulator_model,
)
from fraud_lab.schemas import Transaction
from fraud_lab.simulator import generate_transactions


def _is_ieee_data(path: Path) -> bool:
    return "ieee" in str(path) or path.name == "prepared.csv"


def cmd_download(args: argparse.Namespace) -> None:
    download(Path(args.output))


def cmd_prepare(args: argparse.Namespace) -> None:
    prepare(
        raw_dir=Path(args.input),
        output=Path(args.output),
        sample=args.sample,
        train_frac=args.train_frac,
    )


def cmd_generate(args: argparse.Namespace) -> None:
    txs = generate_transactions(n=args.n, fraud_rate=args.fraud_rate, seed=args.seed)
    df = transactions_to_dataframe(txs)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    fraud_count = int(df["is_fraud"].sum())
    print(f"Wrote {len(df)} transactions ({fraud_count} fraud) → {out}")


def cmd_train(args: argparse.Namespace) -> None:
    path = Path(args.input)
    if not path.exists():
        print(f"No data at {path}")
        if _is_ieee_data(path):
            print("Run: fraud-lab download && fraud-lab prepare")
        else:
            print("Run: fraud-lab generate")
        sys.exit(1)

    df = pd.read_csv(path)

    if args.source == "ieee" or _is_ieee_data(path):
        meta = load_meta(path)
        feature_columns = meta["feature_columns"]
        label_col = meta["label_col"]
        time_col = meta["time_col"]
        model, metrics = train_model(
            df,
            feature_columns=feature_columns,
            label_col=label_col,
            estimator=args.model,
            split=args.split,
            train_frac=args.train_frac,
            time_col=time_col,
        )
    else:
        model, metrics = train_simulator_model(df, estimator=args.model)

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
    if model_path.exists():
        model = SklearnFraudModel.load(model_path)
    else:
        print("No trained model found — using rule-based baseline")
        model = RuleBasedModel()

    df_path = Path(args.input)
    if df_path.exists() and _is_ieee_data(df_path):
        df = pd.read_csv(df_path)
        row = df.sample(1, random_state=args.seed).iloc[0]
        if isinstance(model, SklearnFraudModel):
            score = model.predict_row(row)
            actual = bool(row.get("isFraud", row.get("is_fraud", 0)))
            amount = row.get("TransactionAmt", row.get("amount", 0))
            print(f"Transaction {score.transaction_id}: ${amount:.2f} | fraud={actual}")
            print(
                f"  → P(fraud)={score.fraud_probability}  "
                f"action={score.action}  model={score.model_name}"
            )
        return

    if df_path.exists():
        df = pd.read_csv(df_path)
        row = df.sample(1, random_state=args.seed).iloc[0]
        tx = Transaction(
            transaction_id=row["transaction_id"],
            timestamp=__import__("datetime").datetime.now(),
            user_id="demo",
            amount=row["amount"],
            category=["electronics", "groceries", "clothing", "home", "digital"][
                int(row["category_id"])
            ],
            payment_method=["card", "paypal", "apple_pay"][int(row["payment_id"])],
            device_is_new=bool(row["device_is_new"]),
            ip_country="US",
            billing_country="UK" if row["country_mismatch"] else "US",
            account_age_days=int(row["account_age_days"]),
            transactions_last_hour=int(row["transactions_last_hour"]),
            transactions_last_day=int(row["transactions_last_day"]),
            hour_of_day=int(row["hour_of_day"]),
            is_fraud=bool(row["is_fraud"]),
        )
    else:
        tx = generate_transactions(n=1, seed=args.seed)[0]

    if isinstance(model, RuleBasedModel):
        score = model.predict(tx)
    else:
        score = model.predict_transaction(tx)

    print(f"Transaction {tx.transaction_id}: ${tx.amount:.2f} | fraud={tx.is_fraud}")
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

    gen = sub.add_parser("generate", help="Generate simulated checkout data")
    gen.add_argument("-n", type=int, default=10_000)
    gen.add_argument("--fraud-rate", type=float, default=0.03)
    gen.add_argument("--seed", type=int, default=42)
    gen.add_argument("-o", "--output", default="data/transactions.csv")
    gen.set_defaults(func=cmd_generate)

    train = sub.add_parser("train", help="Train a fraud classifier")
    train.add_argument("-i", "--input", default=str(DEFAULT_PREPARED))
    train.add_argument("-o", "--output", default="models/fraud_model.joblib")
    train.add_argument("--model", choices=["logistic", "random_forest"], default="logistic")
    train.add_argument(
        "--split",
        choices=["temporal", "random"],
        default="temporal",
        help="temporal=train on past, test on future (default for IEEE)",
    )
    train.add_argument("--train-frac", type=float, default=0.7)
    train.add_argument("--source", choices=["ieee", "sim"], default=None)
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
