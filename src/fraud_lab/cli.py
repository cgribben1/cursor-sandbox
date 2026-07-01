from __future__ import annotations

import argparse
import sys
from pathlib import Path

from fraud_lab.simulator import generate_transactions
from fraud_lab.features import transactions_to_dataframe
from fraud_lab.model import RuleBasedModel, SklearnFraudModel, train_model


def cmd_generate(args: argparse.Namespace) -> None:
    txs = generate_transactions(n=args.n, fraud_rate=args.fraud_rate, seed=args.seed)
    df = transactions_to_dataframe(txs)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    fraud_count = df["is_fraud"].sum()
    print(f"Wrote {len(df)} transactions ({fraud_count} fraud) → {out}")


def cmd_train(args: argparse.Namespace) -> None:
    path = Path(args.input)
    if not path.exists():
        print(f"No data at {path}. Run: fraud-lab generate")
        sys.exit(1)
    import pandas as pd

    df = pd.read_csv(path)
    model, metrics = train_model(df, estimator=args.model)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(out)
    print(f"Saved model → {out}")
    for split, m in metrics.items():
        print(f"  {split}: precision={m['precision']} recall={m['recall']} f1={m['f1']}")


def cmd_score(args: argparse.Namespace) -> None:
    import pandas as pd
    from fraud_lab.schemas import Transaction

    model_path = Path(args.model)
    if model_path.exists():
        model = SklearnFraudModel.load(model_path)
    else:
        print("No trained model found — using rule-based baseline")
        model = RuleBasedModel()

    # Score a few random transactions from the dataset for demo
    df_path = Path(args.input)
    if df_path.exists():
        import random
        df = pd.read_csv(df_path)
        row = df.sample(1, random_state=args.seed).iloc[0]
        tx = Transaction(
            transaction_id=row["transaction_id"],
            timestamp=__import__("datetime").datetime.now(),
            user_id="demo",
            amount=row["amount"],
            category=["electronics","groceries","clothing","home","digital"][int(row["category_id"])],
            payment_method=["card","paypal","apple_pay"][int(row["payment_id"])],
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
        txs = generate_transactions(n=1, seed=args.seed)
        tx = txs[0]

    if isinstance(model, RuleBasedModel):
        score = model.predict(tx)
    else:
        score = model.predict_transaction(tx)

    print(f"Transaction {tx.transaction_id}: ${tx.amount:.2f} | fraud={tx.is_fraud}")
    print(f"  → P(fraud)={score.fraud_probability}  action={score.action}  model={score.model_name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="E-commerce fraud detection lab")
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="Generate simulated checkout data")
    gen.add_argument("-n", type=int, default=10_000)
    gen.add_argument("--fraud-rate", type=float, default=0.03)
    gen.add_argument("--seed", type=int, default=42)
    gen.add_argument("-o", "--output", default="data/transactions.csv")
    gen.set_defaults(func=cmd_generate)

    train = sub.add_parser("train", help="Train a fraud classifier")
    train.add_argument("-i", "--input", default="data/transactions.csv")
    train.add_argument("-o", "--output", default="models/fraud_model.joblib")
    train.add_argument("--model", choices=["logistic", "random_forest"], default="logistic")
    train.set_defaults(func=cmd_train)

    score = sub.add_parser("score", help="Score a sample transaction")
    score.add_argument("-i", "--input", default="data/transactions.csv")
    score.add_argument("-m", "--model", default="models/fraud_model.joblib")
    score.add_argument("--seed", type=int, default=7)
    score.set_defaults(func=cmd_score)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
