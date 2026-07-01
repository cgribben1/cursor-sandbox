# Lab 03: Baseline Model

## Goal

Ship a simple anomaly detector before touching sklearn — this is what good ML teams do first.

## The baseline: Z-score

`src/traffic_ml_lab/ml/models.py` → `ZScoreModel`

For each key metric, compute:

```
z = |value - mean| / std
```

Flag anomaly if any `z > threshold` (default 3.0).

## Steps

1. Start server — it loads `ZScoreModel` by default (no training needed).

2. Keep scenario on `baseline` for 2 minutes. Watch anomaly score stay low.

3. Switch to `spike`. Within ~30s you should see the anomaly banner.

4. Inspect a prediction:
   ```bash
   curl -X POST http://localhost:8000/api/predict | python -m json.tool
   ```
   Look at `explanation.z_scores` — which feature triggered?

5. Try `ddos` and `drift`. Which scenarios does the baseline catch? Which does it miss?

## Evaluation exercise

Generate labeled data, then write a quick eval script:

```python
# scripts/eval_baseline.py (you write this)
# For each row in feature_windows.jsonl:
#   - run ZScoreModel.predict()
#   - compare to label_anomaly
# Report: precision, recall, F1
```

## Questions to answer

- Why is a baseline valuable even if accuracy is low?
- What are false positives costing you? False negatives?
- How would you set different thresholds for `requests_per_second` vs `error_rate`?

## Stretch goals

- Implement `ThresholdModel` with per-feature configurable thresholds loaded from YAML
- Add prediction latency measurement — is inference < 10ms?
- Plot ROC curve by sweeping the z-score threshold

## Next

→ [Lab 04: Train sklearn Model](04_train_sklearn.md)
