from __future__ import annotations

import random
import uuid
from datetime import datetime, timedelta, timezone

from fraud_lab.schemas import Transaction

CATEGORIES = ["electronics", "groceries", "clothing", "home", "digital"]
PAYMENT_METHODS = ["card", "paypal", "apple_pay"]
COUNTRIES = ["US", "UK", "DE", "FR", "CA", "AU", "JP", "BR", "NG", "RU"]

# Per-user velocity tracking during generation
_user_history: dict[str, list[datetime]] = {}


def _reset_state() -> None:
    _user_history.clear()


def _record_and_count(user_id: str, ts: datetime) -> tuple[int, int]:
    if user_id not in _user_history:
        _user_history[user_id] = []
    history = _user_history[user_id]
    history.append(ts)
    last_hour = sum(1 for t in history if (ts - t).total_seconds() < 3600)
    last_day = sum(1 for t in history if (ts - t).total_seconds() < 86400)
    return last_hour, last_day


def _legit_transaction(user_id: str, ts: datetime, account_age: int) -> Transaction:
    country = random.choice(COUNTRIES[:7])  # common countries
    amount = round(random.lognormvariate(3.5, 0.8), 2)  # ~$30 median
    amount = min(amount, 500.0)
    tx_last_hour, tx_last_day = _record_and_count(user_id, ts)

    return Transaction(
        transaction_id=str(uuid.uuid4())[:8],
        timestamp=ts,
        user_id=user_id,
        amount=amount,
        category=random.choice(CATEGORIES),
        payment_method=random.choice(PAYMENT_METHODS),
        device_is_new=random.random() < 0.05,
        ip_country=country,
        billing_country=country,
        account_age_days=account_age,
        transactions_last_hour=tx_last_hour,
        transactions_last_day=tx_last_day,
        hour_of_day=ts.hour,
        is_fraud=False,
    )


def _fraud_transaction(
    user_id: str, ts: datetime, account_age: int, pattern: str
) -> Transaction:
    tx_last_hour, tx_last_day = _record_and_count(user_id, ts)

    if pattern == "card_testing":
        amount = round(random.uniform(0.50, 5.00), 2)
        device_is_new = True
        ip_country = random.choice(COUNTRIES)
        billing_country = random.choice(COUNTRIES)
        category = "digital"
        # artificially inflate velocity for card testing
        tx_last_hour = random.randint(5, 15)

    elif pattern == "account_takeover":
        amount = round(random.uniform(200, 2000), 2)
        device_is_new = True
        ip_country = random.choice(COUNTRIES[7:])  # unusual country
        billing_country = random.choice(COUNTRIES[:5])
        category = "electronics"
        tx_last_hour = random.randint(1, 3)

    elif pattern == "velocity":
        amount = round(random.uniform(50, 300), 2)
        device_is_new = random.random() < 0.5
        country = random.choice(COUNTRIES)
        ip_country = billing_country = country
        category = random.choice(CATEGORIES)
        tx_last_hour = random.randint(8, 20)

    else:  # geo_mismatch
        amount = round(random.uniform(100, 800), 2)
        device_is_new = random.random() < 0.3
        ip_country = random.choice(COUNTRIES[7:])
        billing_country = random.choice(COUNTRIES[:5])
        category = random.choice(CATEGORIES)
        tx_last_hour = random.randint(1, 4)

    return Transaction(
        transaction_id=str(uuid.uuid4())[:8],
        timestamp=ts,
        user_id=user_id,
        amount=amount,
        category=category,
        payment_method=random.choice(PAYMENT_METHODS),
        device_is_new=device_is_new,
        ip_country=ip_country,
        billing_country=billing_country,
        account_age_days=account_age,
        transactions_last_hour=tx_last_hour,
        transactions_last_day=tx_last_day,
        hour_of_day=ts.hour,
        is_fraud=True,
    )


FRAUD_PATTERNS = ["card_testing", "account_takeover", "velocity", "geo_mismatch"]


def generate_transactions(
    n: int = 10_000,
    fraud_rate: float = 0.03,
    seed: int = 42,
) -> list[Transaction]:
    """Generate a labeled dataset of checkout transactions."""
    random.seed(seed)
    _reset_state()

    transactions: list[Transaction] = []
    base_time = datetime(2025, 6, 1, 12, 0, tzinfo=timezone.utc)
    n_users = 2000

    for i in range(n):
        user_id = f"user_{random.randint(0, n_users):04d}"
        account_age = random.randint(1, 1000)
        ts = base_time + timedelta(minutes=i * 0.5 + random.randint(0, 30))

        if random.random() < fraud_rate:
            pattern = random.choice(FRAUD_PATTERNS)
            tx = _fraud_transaction(user_id, ts, account_age, pattern)
        else:
            tx = _legit_transaction(user_id, ts, account_age)

        transactions.append(tx)

    return transactions
