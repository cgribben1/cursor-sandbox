# Traffic ML Lab

A hands-on project for practicing **ML system design** with a **real-time traffic simulator**. Generate live HTTP-like events, extract streaming features, run anomaly detection, and iteratively improve your models through guided labs.

```
┌─────────────────┐     ┌──────────────┐     ┌───────────────────┐
│ Traffic         │────▶│ Event Store  │────▶│ Feature Pipeline  │
│ Simulator       │     │ (ring+SQLite)│     │ (30s windows)     │
└─────────────────┘     └──────┬───────┘     └────────┬──────────┘
                               │                        │
                               ▼                        ▼
                        ┌──────────────┐     ┌───────────────────┐
                        │  WebSocket   │     │  Model Registry   │
                        │  (live feed) │     │  z-score / IF     │
                        └──────┬───────┘     └────────┬──────────┘
                               │                        │
                               └──────────┬─────────────┘
                                          ▼
                                   ┌─────────────┐
                                   │  Dashboard  │
                                   └─────────────┘
```

## Quick start

```bash
# Install
pip install -e .

# Start simulator + API + dashboard
traffic-lab serve
# → http://localhost:8000
```

Open the dashboard, switch scenarios (`baseline` → `spike` → `ddos`), and watch metrics + anomaly scores update in real time.

## Scenarios

| Scenario | What it simulates |
|----------|-------------------|
| `baseline` | Normal API traffic |
| `spike` | Periodic 10× traffic burst (flash sale) |
| `ddos` | Sustained attack — high RPS, bot-heavy |
| `drift` | Gradual latency degradation |
| `cascading_failure` | Errors → latency → partial recovery |
| `mixed` | Rotates through all scenarios |

## ML workflow

```bash
# 1. Generate labeled training data (~10 min of simulated traffic)
python scripts/generate_data.py --minutes 10

# 2. Train Isolation Forest
python scripts/train.py

# 3. Hot-reload into running server
curl -X POST http://localhost:8000/api/model/reload
```

Out of the box, the server starts with a **z-score baseline** (no training required). Train sklearn when you're ready for Lab 04.

## API endpoints

| Endpoint | Description |
|----------|-------------|
| `GET /` | Live dashboard |
| `GET /api/metrics` | System stats |
| `GET /api/features/latest` | Current feature vector |
| `POST /api/predict` | Run inference now |
| `POST /api/simulator/scenario` | Switch scenario |
| `WS /ws/events` | Live event stream |
| `WS /ws/predictions` | Live predictions |

## Learning path

Start with the guided labs in [`labs/`](labs/):

1. **Streaming fundamentals** — event → feature → predict loop
2. **Feature engineering** — sliding windows, labels
3. **Baseline model** — z-score before sklearn
4. **Train sklearn** — offline training → online serving
5. **System design** — scale to 100K RPS on a whiteboard
6. **Custom model** — plug in your own approach

## Project structure

```
src/traffic_ml_lab/
  simulator/     # Traffic generation + scenarios
  pipeline/      # Event store + feature extraction
  ml/            # Models + registry
  dashboard/     # Real-time UI
  server.py      # FastAPI app
scripts/
  generate_data.py
  train.py
labs/            # Step-by-step exercises
tests/
```

## Run tests

```bash
pytest
```

## What you'll practice

- Streaming feature computation (sliding windows)
- Train/serve separation with hot model reload
- Baseline-before-ML workflow
- Anomaly detection on operational metrics
- System design tradeoffs (latency, skew, fallbacks)
- Iterative model improvement with ground-truth labels

## Stretch ideas

- Add traffic forecasting for autoscaling
- Replace SQLite with Kafka + Flink
- Build an ensemble model (Lab 06)
- Add Prometheus metrics export
- Implement online learning with `river`

Happy building.
