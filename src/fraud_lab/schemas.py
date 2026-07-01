from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


@dataclass
class Transaction:
    """A single e-commerce checkout attempt."""

    transaction_id: str
    timestamp: datetime
    user_id: str
    amount: float
    category: str
    payment_method: str
    device_is_new: bool
    ip_country: str
    billing_country: str
    account_age_days: int
    transactions_last_hour: int
    transactions_last_day: int
    hour_of_day: int
    is_fraud: bool  # ground-truth label (simulator only)


@dataclass
class FraudScore:
    transaction_id: str
    fraud_probability: float
    is_fraud: bool
    model_name: str
    action: str  # allow | review | block
