# Fraud Lab

E-commerce **checkout fraud detection** on IEEE-CIS Kaggle data.

## Setup

```bash
pip install -e ".[kaggle,api,feast]"
```

Optional Postgres, Redis, and Redpanda (Kafka-compatible) via Docker:

```bash
docker compose up -d    # postgres:5432, redis:6379, redpanda:19092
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

### 6. Hybrid serving (offline DB + streaming Kafka → Redis → API)

Production-shaped path: **static features** in SQL preloaded to Redis; **velocity** never stored in SQL — it arrives via Kafka and lands in Redis.

```
prepare (offline) ──► SQLite ──► Redis DB 0  (fraud:txn:{id})
train-period warm ──► Redis DB 1  (stream:card:{card}:events ZSETs)

holdout event ──► Kafka ──► stream-consumer ──► Redis DB 1 (stream:txn:{id})

API /score (hybrid) ──► merge offline + streaming from Redis ──► model
```

**Streaming features** (never in SQL): `txns_last_30min`, `txns_last_hour`, `txns_last_day`, `amt_vs_card_mean`

**Offline features** (SQL → Redis): everything else (`card1`, `email_mismatch`, `log_amount`, …)

```bash
# One-shot replay (in-memory Kafka — no broker needed)
fraud-lab replay --target kafka --memory-bus --limit 500

# Full stack with Redpanda
docker compose up -d redis redpanda
fraud-lab train
fraud-lab stream-warm          # warm train-period card timelines (Redis DB 1)
fraud-lab seed-db --holdout-only   # offline features only → SQLite + Redis DB 0

# Terminal 1 — consumer
fraud-lab stream-consumer --kafka-bootstrap localhost:19092

# Terminal 2 — API
fraud-lab serve --feature-source hybrid

# Terminal 3 — publish holdout + score via API
fraud-lab replay --target kafka --limit 5000

fraud-lab iterate --name hybrid-v1 --target kafka --memory-bus --limit 5000
```

| Path | Feature source | What it simulates |
|------|----------------|-------------------|
| `db` / `redis` | Offline only | Static lookups (no velocity — incomplete for scoring) |
| `feast` | Feast → Redis | Legacy: all features materialized offline |
| `hybrid` | Redis DB 0 + DB 1 | **Production path** — offline + streaming merge |
| `stream` | Direct Redis | CLI-only online velocity (no API/Kafka) |
| `kafka` | hybrid API + event bus | End-to-end: publish → consumer → API |

### 7. Legacy API modes (Feast / SQLite)

```bash
fraud-lab seed-db
fraud-lab serve --feature-source feast
fraud-lab replay --target api --feature-source feast --limit 5000
```

### 8. Stream replay (CLI-only, no Kafka)

```bash
fraud-lab replay --target stream --limit 5000
```

Flow per holdout event:

1. Warm Redis from **train period**
2. `ZADD` → `ZCOUNT` windows → score inline (no API)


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
  feast_engineering.py  # offline vs streaming column split
  storage.py            # SQLite (offline features only)
  feature_store.py      # Redis offline preload + hybrid fetch
  stream_state.py       # ZSET velocity state + stream:txn:{id}
  kafka_events.py       # Kafka/Redpanda + in-memory event bus
  replay_kafka.py       # publish → consumer → hybrid API
  stream_replay.py      # CLI-only stream scoring
  api.py                # FastAPI (feature_source=hybrid)
  replay_http.py        # HTTP replay client
  ieee.py               # download, prepare, temporal split
  metrics.py            # model, business, distribution, system metrics
  tracking.py           # iteration manifests
  model.py              # sklearn classifier + replay
  cli.py                # all commands
feature_repo/           # Feast feature definitions (legacy mode)
runs/
```

## Commands

| Command | Description |
|---------|-------------|
| `download` | Pull IEEE-CIS from Kaggle |
| `prepare` | Join, feature-engineer, save CSV |
| `train` | Fit model (temporal split) |
| `seed-db` | Offline features → SQLite + Redis (no velocity) |
| `stream-warm` | Warm train-period stream state (Redis DB 1) |
| `stream-consumer` | Kafka → streaming features in Redis |
| `serve` | Scoring API (`--feature-source hybrid` recommended) |
| `replay` | Score holdout (`--target batch\|api\|stream\|kafka`) |
| `iterate` | Train + replay + save iteration manifest |
| `runs list/show/compare` | Inspect iteration history |
| `score` | Score one sample transaction |

## Tests

```bash
pytest   # synthetic IEEE + tracking tests (no Kaggle needed)
```
