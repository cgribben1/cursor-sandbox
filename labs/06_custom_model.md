# Lab 06: Plug In Your Own Model

## Goal

Replace the stock model with your own implementation — this is where the real learning happens.

## Interface

All models implement `AnomalyModel` in `src/traffic_ml_lab/ml/models.py`:

```python
class AnomalyModel(ABC):
    name: str
    version: str

    def predict(self, features: WindowFeatures) -> PredictionResult:
        ...

    def save(self, path: Path) -> None: ...
```

## Option A: New sklearn model

1. Create `src/traffic_ml_lab/ml/my_model.py`
2. Subclass `AnomalyModel`
3. Train in a script, save to `models/custom_model.joblib`
4. Add your path to `ModelRegistry._load_best()` candidates

## Option B: Deep learning (PyTorch/TensorFlow)

1. Export to ONNX
2. Load in a new `OnnxModel(AnomalyModel)` class
3. Watch inference latency — add timing to `predict()`

## Option C: LLM-based explanation layer

Keep the Isolation Forest for detection, but add an explanation step:

```python
def explain(self, features: WindowFeatures, prediction: PredictionResult) -> str:
    # "Error rate spiked 8× above baseline, bot_ratio=0.82 — likely DDoS"
    ...
```

Return it in `PredictionResult.explanation`.

## Option D: Multi-model ensemble

```python
class EnsembleModel(AnomalyModel):
    def __init__(self, models: list[AnomalyModel], weights: list[float]):
        ...

    def predict(self, features):
        # weighted vote on is_anomaly
        ...
```

## Evaluation checklist

Before calling your model "done":

- [ ] Precision > 0.7 on held-out `feature_windows.jsonl`
- [ ] Recall > 0.8 on `ddos` and `cascading_failure` scenarios
- [ ] P99 inference latency < 50ms
- [ ] Graceful fallback when model file is missing
- [ ] No feature leakage (labels not in FEATURE_COLUMNS)

## Ideas for advanced projects

| Project | Skills practiced |
|---------|-----------------|
| Online learning with `river` | Streaming ML, concept drift |
| Graph-based bot detection | User-session graphs, GNN |
| Causal anomaly attribution | Root cause analysis |
| Kubernetes autoscaler hook | ML → infrastructure integration |
| Flink feature pipeline | Distributed stream processing |

## Share your work

The best way to solidify system design knowledge is to explain your architecture to someone else. Write up your design in a `docs/my-architecture.md` and note:

- What you'd do differently at 10× scale
- What broke when you tested it
- What the baseline caught that your model didn't (and vice versa)
