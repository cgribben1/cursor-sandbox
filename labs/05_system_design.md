# Lab 05: System Design

## Goal

Practice designing the **production** version of this system. Use the simulator as your workload generator while you whiteboard.

## Current architecture (toy version)

```mermaid
flowchart LR
    Sim[Traffic Simulator] --> Store[(SQLite + Ring Buffer)]
    Store --> WS[WebSocket Fanout]
    Store --> FP[Feature Pipeline]
    FP --> ML[Model Registry]
    ML --> PWS[Prediction WS]
    WS --> UI[Dashboard]
    PWS --> UI
```

Everything runs in one Python process. This is intentional — it's a lab, not production.

## Design exercise

Whiteboard how you'd evolve this to handle **100K events/sec** across 3 regions.

### Components to discuss

| Component | Toy version | Production question |
|-----------|-------------|---------------------|
| Ingestion | In-memory deque | Kafka vs Kinesis vs Pulsar? |
| Feature store | Computed on the fly | Feast, Tecton, or custom Redis? |
| Model serving | In-process sklearn | Triton, Seldon, or batch+cache? |
| Storage | SQLite | ClickHouse, BigQuery, S3? |
| Monitoring | Dashboard charts | Prometheus + Grafana? |

### Key design questions

1. **Latency budget**: Feature computation + inference must complete in < 1s. Where do you spend it?

2. **Training/serving skew**: Features computed differently offline vs online are the #1 production ML bug. How do you prevent it?

3. **Cold start**: New deploy has no model. What's the fallback? (Hint: keep the z-score baseline!)

4. **Feedback loop**: How do you collect ground-truth labels in production when you don't know the scenario?

5. **Autoscaling**: Can your model predict traffic 5 minutes ahead to scale pods? (Stretch project!)

## Scenario: system design interview

*“Design a real-time anomaly detection system for API gateway traffic. Detect DDoS and cascading failures within 60 seconds. 50K RPS, 99.9% availability.”*

Use this rubric to self-grade:

- [ ] Drew clear data flow diagram
- [ ] Identified SLIs (detection latency, false positive rate, availability)
- [ ] Chose streaming vs batch for features (and justified)
- [ ] Addressed model retraining pipeline
- [ ] Discussed failure modes (model down, Kafka lag, feature store stale)
- [ ] Estimated rough cost (ingestion, storage, compute)

## Stretch project: traffic forecasting

Build a second model that predicts `requests_per_second` 5 minutes ahead:

- Features: last 6 windows of RPS, hour-of-day, day-of-week
- Model: simple linear regression or Prophet
- Serve via `/api/forecast`
- Use it to recommend a replica count: `replicas = ceil(predicted_rps / 500)`

## Next

→ [Lab 06: Custom Model](06_custom_model.md)
