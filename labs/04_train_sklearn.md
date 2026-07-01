# Lab 04: Train a sklearn Model

## Goal

Run the full offline training → model artifact → online serving loop.

## Steps

1. **Generate training data** (if you haven't already):
   ```bash
   python scripts/generate_data.py --minutes 10 --rate 50
   ```

2. **Train Isolation Forest**:
   ```bash
   python scripts/train.py
   ```
   This saves `models/isolation_forest.joblib`.

3. **Hot-reload** into the running server:
   ```bash
   curl -X POST http://localhost:8000/api/model/reload
   ```

4. **Verify** the dashboard shows `isolation_forest` in the status pill.

5. Cycle through scenarios and compare detection vs the z-score baseline.

## How training works

```
events.db → sliding 30s windows → feature matrix X
                                → labels (label_anomaly)
         → IsolationForest.fit(X)
         → joblib dump → models/
         → ModelRegistry loads on reload
```

## Exercise: improve the model

Try these one at a time and measure impact:

1. Change `contamination` hyperparameter in `train.py`
2. Add feature scaling (`StandardScaler` before IsolationForest)
3. Use `RandomForestClassifier` with true labels instead of unsupervised detection

## Questions to answer

- Why do we use `joblib` instead of pickling directly?
- What happens if you train on only `baseline` data?
- How often should you retrain in production? What triggers a retrain?

## Stretch goals

- Add model versioning: save as `models/isolation_forest_v{timestamp}.joblib`
- Implement A/B testing: serve baseline to 10% of prediction requests
- Add a `/api/model/metrics` endpoint with precision/recall from a holdout set

## Next

→ [Lab 05: System Design](05_system_design.md)
