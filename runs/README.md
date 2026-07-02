# Iteration runs

Each `fraud-lab iterate` call records a manifest under `runs/iter-NNN-<name>/manifest.json`.

## Manifest sections

| Section | What it captures |
|---------|------------------|
| `config` | Model, thresholds, features, cost assumptions |
| `train_metrics` | Train + temporal test split metrics |
| `evaluation.model` | Precision, recall, F1, PR-AUC, ROC-AUC, confusion matrix |
| `evaluation.business` | Fraud prevented/missed USD, review costs, net value, analyst hours |
| `evaluation.prediction_distribution` | Score histogram, percentiles, action rates, class separation |
| `evaluation.system` | Throughput, latency (when measured), error rate placeholder |

## Commands

```bash
# Record an iteration (train + replay + save manifest)
fraud-lab iterate --name baseline --description "Logistic regression, default thresholds"

# Compare iterations
fraud-lab runs list
fraud-lab runs show iter-001
fraud-lab runs compare iter-001 iter-002
```

## Future: live system metrics

When you add an API / Kafka / Redis feature store, populate `evaluation.system` with:

- `latency_ms.p50/p95/p99` — scoring path latency
- `throughput_tps` — sustained requests/sec
- `error_rate` — failed scores / total requests
- `mode` — e.g. `api`, `kafka_consumer`, `redis_feature_store`

The schema already accepts these fields; batch replay fills them today with `batch_replay` mode.
