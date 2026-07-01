# Fraud Lab

E-commerce **checkout fraud detection** — start small, iterate.

Simulates checkout transactions (some fraudulent, most legit), trains a classifier, and scores transactions with a recommended action: `allow` / `review` / `block`.

## The problem

> **Is this checkout attempt fraudulent?**

| Input | Example |
|-------|---------|
| Amount | $247.00 |
| Device | New device |
| Velocity | 8 transactions in the last hour |
| Geo | IP in Nigeria, billing in US |

| Output | Example |
|--------|---------|
| P(fraud) | 0.87 |
| Action | `block` |

## Fraud patterns simulated

| Pattern | What it looks like |
|---------|-------------------|
| **Card testing** | Many small charges ($0.50–$5) in quick succession |
| **Account takeover** | New device + large purchase + unusual country |
| **Velocity** | 8–20 transactions per hour |
| **Geo mismatch** | IP country ≠ billing country |

## Quick start

```bash
pip install -e .

# 1. Generate 10k labeled transactions
fraud-lab generate

# 2. Train a classifier (logistic regression by default)
fraud-lab train

# 3. Score a sample transaction
fraud-lab score
```

## Project layout

```
src/fraud_lab/
  simulator.py   # generates fake checkout data with fraud patterns
  features.py    # turns transactions into ML features
  model.py       # rule baseline + sklearn classifier
  cli.py         # generate / train / score commands
data/            # generated CSV (gitignored)
models/          # trained model (gitignored)
```

## Iteration path

| Step | What to do |
|------|-----------|
| **Now** | Run generate → train → score |
| **Next** | Compare rules baseline vs logistic regression vs random forest |
| **Then** | Tune the review/block thresholds for precision vs recall |
| **Later** | Add a real-time stream + dashboard |
| **Later** | Add a human review queue for `action=review` |

## Metrics that matter

Don't use accuracy — fraud is ~3% of transactions. Focus on:

- **Precision** — of flagged transactions, how many are actually fraud?
- **Recall** — what % of fraud are we catching?
- **$ cost** — false blocks annoy customers; missed fraud costs money

## Example output

```
$ fraud-lab train
Saved model → models/fraud_model.joblib
  train: precision=0.82 recall=0.76 f1=0.79
  test:  precision=0.71 recall=0.68 f1=0.69

$ fraud-lab score
Transaction a3f2b1c8: $1.20 | fraud=True
  → P(fraud)=0.91  action=block  model=logistic
```
