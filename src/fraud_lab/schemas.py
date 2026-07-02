from __future__ import annotations

from dataclasses import dataclass


@dataclass
class FraudScore:
    transaction_id: str
    fraud_probability: float
    is_fraud: bool
    model_name: str
    action: str  # allow | review | block
