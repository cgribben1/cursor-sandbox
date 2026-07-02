# Fraud Lab

E-commerce **checkout fraud detection** on IEEE-CIS Kaggle data.

## Setup

```bash
pip install -e ".[kaggle,api,feast]"
```

Optional Postgres + Redis via Docker:

```bash
docker compose up -d    # postgres:5432, redis:6379
```

Local default uses **SQLite** (`data/fraud.db`) + **Redis** — no Docker required.

## Workflow

### 1. Download

```bash
fraud-lab download                    # ~130MB zip → data/ieee/raw/
```

### 2. Prepare

```bash
fraud-lab prepare                     # join + engineer → data/ieee/prepared.csv
# Or faster for dev:
fraud-lab prepare --sample 50000
```

**Engineered features** (via `feast_engineering.py`, point-in-time per card):

- `txns_last_30min`, `txns_last_hour`, `txns_last_day` — velocity windows
- `email_mismatch`, `amt_vs_card_mean`, `is_night`

Uses **`train_transaction.csv` + `train_identity.csv` only** — not Kaggle's test file.

### 3. Train on the past

```bash
fraud-lab train                       # temporal split: first 70% → train
```

### 4. Replay the future as "live" scoring

```bash
fraud-lab replay                      # score last 30% (batch, fast)
fraud-lab replay --rate 50            # 50 txns/sec (streaming simulation)
fraud-lab replay --measure-latency    # row-by-row latency percentiles
```

### 5. Record an iteration (train + replay + manifest)

```bash
fraud-lab iterate --name baseline \
  --description "Logistic regression, default thresholds"

fraud-lab runs list
fraud-lab runs show iter-001
fraud-lab runs compare iter-001 iter-002
```

Each iteration saves `runs/iter-NNN-<name>/manifest.json` with:

- **Model metrics** — precision, recall, F1, PR-AUC, ROC-AUC, confusion matrix
- **Business outcomes** — fraud prevented/missed USD, review costs, net value, analyst hours
- **Prediction distribution** — score histogram, percentiles, action rates, class separation
- **System metrics** — throughput/latency today; API/Kafka/Redis fields reserved for later

Tune business assumptions with `--review-cost`, `--block-fp-cost`, `--analyst-minutes`.

### 6. Feast feature store + system simulation

```bash
# SQLite + Feast parquet + materialize to Redis online store
fraud-lab seed-db

# Terminal 1 — features from SQLite (normalized DB lookups)
fraud-lab serve --feature-source db

# Terminal 2 — replay holdout through API
fraud-lab replay --target api --limit 5000

# Terminal 1 — features from Feast online store (Redis backend)
fraud-lab serve --feature-source feast

# Record iterations
fraud-lab iterate --name feast-v1 --target api --feature-source feast --limit 5000
fraud-lab runs compare iter-002 iter-004
```

| Path | Feature source | What it simulates |
|------|----------------|-------------------|
| `db` | SQLite | Normalized tables, per-request lookups |
| `feast` | Feast → Redis | Materialized feature store (velocity precomputed offline) |
| `redis` | Legacy raw Redis keys | Manual cache warm (optional) |
| `stream` | Live Redis state | **Online velocity** — train-warmed ZSETs, no precompute |

### 7. Stream replay (online velocity, Kafka-like)

Simulates events arriving one-by-one. Velocity is computed incrementally from Redis — **not** read from parquet/Feast materialization.

```bash
# Requires Redis running; uses separate Redis DB (db=1) for stream state
fraud-lab replay --target stream --limit 5000
fraud-lab iterate --name stream-v1 --target stream --limit 5000
```

Flow per holdout event (in `TransactionDT` order):

1. Warm Redis from **train period** (historical card timelines)
2. For each holdout event: `ZADD` → `ZCOUNT` windows → score → update amount stats
3. Velocity features match batch logic but are computed live

This is the path to extend later with Kafka (event bus) + Flink (aggregations).

## How train vs test works

```
train_transaction.csv (590k rows, labeled)
│
├── first 70% by TransactionDT  →  TRAIN   (model learns)
└── last  30% by TransactionDT  →  REPLAY  (score as "live", evaluate)
```

No random shuffle. No Kaggle test file needed.

## What it predicts

> **Is this checkout fraudulent?** → P(fraud) + action: `allow` / `review` / `block`

## Project layout

```
src/fraud_lab/
  feast_engineering.py  # velocity + derived features (offline)
  stream_state.py   # incremental Redis velocity state
  stream_replay.py  # Kafka-like holdout replay
feature_repo/      # Feast feature definitions
  feature_store.py  # Redis cache warm + fetch
  api.py         # FastAPI scoring service
  replay_http.py # HTTP replay client
  ieee.py        # download, prepare, temporal split
  metrics.py     # model, business, distribution, system metrics
  tracking.py    # iteration manifests
  model.py       # sklearn classifier + replay
  cli.py         # all commands
runs/            # iteration manifests (see runs/README.md)
data/ieee/raw/   # Kaggle CSVs (gitignored)
models/
```

## Commands

| Command | Description |
|---------|-------------|
| `download` | Pull IEEE-CIS from Kaggle |
| `prepare` | Join, feature-engineer, save CSV |
| `train` | Fit model (temporal split) |
| `seed-db` | Load prepared data into SQLite + warm Redis |
| `serve` | Run scoring API (`--feature-source db\|redis`) |
| `replay` | Score holdout (`--target batch`, `api`, or `stream`) |
| `iterate` | Train + replay + save iteration manifest |
| `runs list/show/compare` | Inspect iteration history |
| `score` | Score one sample transaction |

## Tests

```bash
pytest   # synthetic IEEE + tracking tests (no Kaggle needed)
```
