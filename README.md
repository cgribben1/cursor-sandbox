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
| `replay` | Score holdout, report metrics |
| `iterate` | Train + replay + save iteration manifest |
| `runs list/show/compare` | Inspect iteration history |
| `score` | Score one sample transaction |

## Tests

```bash
pytest   # synthetic IEEE + tracking tests (no Kaggle needed)
```
