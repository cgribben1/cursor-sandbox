from datetime import timedelta

from feast import Entity, FeatureView, Field, FileSource
from feast.types import Float64, Int64
from feast.value_type import ValueType

transaction = Entity(
    name="transaction_id",
    join_keys=["transaction_id"],
    value_type=ValueType.INT64,
    description="IEEE-CIS checkout transaction",
)

fraud_source = FileSource(
    name="fraud_transaction_source",
    path="../data/feast/fraud_features.parquet",
    timestamp_field="event_timestamp",
)

# Model + engineered features served online
FEATURE_FIELDS = [
    Field(name="TransactionAmt", dtype=Float64),
    Field(name="ProductCD", dtype=Int64),
    Field(name="card1", dtype=Int64),
    Field(name="card2", dtype=Int64),
    Field(name="card3", dtype=Int64),
    Field(name="card5", dtype=Int64),
    Field(name="addr1", dtype=Int64),
    Field(name="dist1", dtype=Int64),
    Field(name="P_emaildomain", dtype=Int64),
    Field(name="R_emaildomain", dtype=Int64),
    Field(name="C1", dtype=Int64),
    Field(name="C2", dtype=Int64),
    Field(name="C3", dtype=Int64),
    Field(name="C4", dtype=Int64),
    Field(name="C5", dtype=Int64),
    Field(name="C13", dtype=Int64),
    Field(name="C14", dtype=Int64),
    Field(name="D1", dtype=Float64),
    Field(name="D2", dtype=Float64),
    Field(name="D3", dtype=Float64),
    Field(name="D4", dtype=Float64),
    Field(name="D15", dtype=Float64),
    Field(name="id_01", dtype=Float64),
    Field(name="id_02", dtype=Float64),
    Field(name="id_03", dtype=Float64),
    Field(name="id_04", dtype=Float64),
    Field(name="id_05", dtype=Float64),
    Field(name="id_13", dtype=Float64),
    Field(name="id_14", dtype=Float64),
    Field(name="id_17", dtype=Float64),
    Field(name="id_18", dtype=Float64),
    Field(name="DeviceType", dtype=Int64),
    Field(name="has_identity", dtype=Int64),
    Field(name="log_amount", dtype=Float64),
    Field(name="hour", dtype=Int64),
    Field(name="txns_last_30min", dtype=Int64),
    Field(name="txns_last_hour", dtype=Int64),
    Field(name="txns_last_day", dtype=Int64),
    Field(name="email_mismatch", dtype=Int64),
    Field(name="amt_vs_card_mean", dtype=Float64),
    Field(name="is_night", dtype=Int64),
    Field(name="isFraud", dtype=Int64),
    Field(name="TransactionDT", dtype=Int64),
]

fraud_transaction_features = FeatureView(
    name="fraud_transaction_features",
    entities=[transaction],
    ttl=timedelta(days=3650),
    schema=FEATURE_FIELDS,
    source=fraud_source,
    online=True,
)

FEATURE_VIEW_NAME = "fraud_transaction_features"
FEATURE_NAMES = [f.name for f in FEATURE_FIELDS if f.name != "isFraud"]
