# Fraud Lab

E-commerce **checkout fraud detection** on IEEE-CIS Kaggle data.

## Setup

```bash
pip install -e ".[kaggle]"
```

Kaggle credentials via `KAGGLE_USERNAME` / `KAGGLE_KEY` env vars, or `~/.kaggle/kaggle.json`.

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
fraud-lab replay                      # score last 30% one-by-one
fraud-lab replay --rate 50            # 50 txns/sec
fraud-lab replay --limit 5000         # first 5000 holdout rows only
```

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
  ieee.py        # download, prepare, temporal split
  model.py       # sklearn classifier + replay
  cli.py         # all commands
data/ieee/raw/   # Kaggle CSVs (gitignored)
data/ieee/prepared.csv
models/
```

## Commands

| Command | Description |
|---------|-------------|
| `download` | Pull IEEE-CIS from Kaggle |
| `prepare` | Join, feature-engineer, save CSV |
| `train` | Fit model (temporal split) |
| `replay` | Stream holdout data, score live |
| `score` | Score one sample transaction |

## Tests

```bash
pytest   # synthetic IEEE tests (no Kaggle needed)
```
