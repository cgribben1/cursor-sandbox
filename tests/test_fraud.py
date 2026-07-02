import pandas as pd

from fraud_lab.simulator import generate_transactions
from fraud_lab.features import transactions_to_dataframe, feature_matrix
from fraud_lab.model import RuleBasedModel, train_simulator_model


def test_generate_has_fraud_labels():
    txs = generate_transactions(n=1000, fraud_rate=0.05, seed=1)
    df = transactions_to_dataframe(txs)
    assert len(df) == 1000
    assert df["is_fraud"].sum() > 0
    assert df["is_fraud"].sum() < 200


def test_rules_flag_obvious_fraud():
    from fraud_lab.schemas import Transaction
    from datetime import datetime, timezone

    model = RuleBasedModel()
    tx = Transaction(
        transaction_id="t1",
        timestamp=datetime.now(timezone.utc),
        user_id="u1",
        amount=1.50,
        category="digital",
        payment_method="card",
        device_is_new=True,
        ip_country="NG",
        billing_country="US",
        account_age_days=30,
        transactions_last_hour=10,
        transactions_last_day=10,
        hour_of_day=3,
        is_fraud=True,
    )
    score = model.predict(tx)
    assert score.fraud_probability > 0.5
    assert score.action in ("review", "block")


def test_train_logistic():
    txs = generate_transactions(n=2000, fraud_rate=0.05, seed=2)
    df = transactions_to_dataframe(txs)
    model, metrics = train_simulator_model(df, estimator="logistic")
    assert metrics["test"]["f1"] > 0.3
    assert metrics["test"]["recall"] > 0.2
