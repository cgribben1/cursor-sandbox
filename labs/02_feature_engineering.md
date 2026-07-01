# Lab 02: Feature Engineering

## Goal

Learn how streaming systems turn raw events into ML-ready feature vectors.

## Key file

`src/traffic_ml_lab/pipeline/feature_store.py` — see `FeaturePipeline.compute()`

## Feature vector (30s window)

| Feature | Description |
|---------|-------------|
| `requests_per_second` | Throughput |
| `error_rate` | Fraction of 4xx/5xx |
| `p50/p95/p99_latency_ms` | Latency percentiles |
| `unique_users` | Distinct user_ids |
| `unique_sessions` | Distinct sessions |
| `bot_ratio` | Fraction of bot traffic |
| `endpoint_entropy` | Request distribution diversity |
| `status_5xx_count` | Server errors |
| `status_4xx_count` | Client errors |

Labels (for training only):
- `label_anomaly` — true during spike/ddos/cascading_failure scenarios
- `label_scenario` — ground-truth scenario name

## Steps

1. Run the server and switch to `ddos` scenario.

2. Fetch the latest feature vector:
   ```bash
   curl http://localhost:8000/api/features/latest | python -m json.tool
   ```

3. Compare `baseline` vs `ddos` — which features change most?

4. Generate offline labeled data:
   ```bash
   python scripts/generate_data.py --minutes 5
   ```
   Inspect `data/feature_windows.jsonl`:
   ```bash
   head -3 data/feature_windows.jsonl | python -m json.tool
   ```

## Exercise

Add a new feature: **`region_entropy`** (same formula as endpoint entropy, but for `region` field).

Hints:
- Edit `WindowFeatures` in `schemas.py`
- Update `FeaturePipeline.compute()` in `feature_store.py`
- Add the column to `FEATURE_COLUMNS` in `ml/models.py`

## Questions to answer

- Why use percentiles instead of mean latency?
- What's the tradeoff between window size (10s vs 60s)?
- How would you handle **late-arriving events** in production?

## Stretch goals

- Add a second window size (e.g., 5min) for slow-burn anomaly detection
- Implement a simple Feature Store API that serves point-in-time correct features
- Compute feature drift between baseline and ddos windows

## Next

→ [Lab 03: Baseline Model](03_baseline_model.md)
