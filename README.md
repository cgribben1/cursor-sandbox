# Fraud Lab

E-commerce **checkout fraud detection** — start small, iterate.

## Two modes

| Mode | Data | Use case |
|------|------|----------|
| **Simulator** | Fake transactions | Quick experiments |
| **IEEE-CIS** | Real Kaggle data | Realistic patterns + replay |

## Simulator (quick start)

```bash
pip install -e .

fraud-lab generate
fraud-lab train -i data/transactions.csv --split random --source sim
fraud-lab score -i data/transactions.csv
```

## IEEE-CIS (real data + replay)

### 1. Setup Kaggle API (one time)

```bash
pip install -e ".[kaggle]"
# Place API token at ~/.kaggle/kaggle.json
# chmod 600 ~/.kaggle/kaggle.json
```

Get credentials from https://www.kaggle.com/settings → **Create New Token**

### 2. Download & prepare

```bash
fraud-lab download                    # ~130MB zip → data/ieee/raw/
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

## How train vs test works (IEEE)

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
  simulator.py   # fake data
  ieee.py        # download, prepare, temporal split
  features.py    # simulator features
  model.py       # rules + sklearn + replay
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
| `train` | Fit model (`--split temporal` default for IEEE) |
| `replay` | Stream holdout data, score live |
| `generate` | Simulator data |
| `score` | Score one sample transaction |

## Tests

```bash
pytest   # includes synthetic IEEE tests (no Kaggle needed)
```
