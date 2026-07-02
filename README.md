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
fraud-lab prepare                     # join + features → data/ieee/prepared.csv
# Or faster for dev:
fraud-lab prepare --sample 50000
```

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

### 6. System simulation (DB vs Redis latency)

```bash
# Load transactions into SQLite + warm Redis cache
fraud-lab seed-db

# Terminal 1 — score via DB lookups (2 queries per request)
fraud-lab serve --feature-source db

# Terminal 2 — replay holdout through API
fraud-lab replay --target api --limit 5000

# Terminal 1 — restart with Redis feature cache (1 GET per request)
fraud-lab serve --feature-source redis

# Record iterations for comparison
fraud-lab iterate --name api-db --target api --feature-source db --limit 5000
fraud-lab iterate --name api-redis --target api --feature-source redis --limit 5000
fraud-lab runs compare iter-002 iter-003
```

The API returns per-request `fetch_latency_ms` (DB or Redis) and `predict_latency_ms`.
Iteration manifests store `fetch_latency_ms` percentiles so you can quantify the Redis speedup.

**DB path:** `SELECT` transaction row + `SELECT` card_stats (normalized schema)  
**Redis path:** single `GET` with pre-merged feature JSON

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
  storage.py     # SQLite transaction store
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
| `replay` | Score holdout (batch or `--target api`) |
| `iterate` | Train + replay + save iteration manifest |
| `runs list/show/compare` | Inspect iteration history |
| `score` | Score one sample transaction |

## Tests

```bash
pytest   # synthetic IEEE + tracking tests (no Kaggle needed)
```
