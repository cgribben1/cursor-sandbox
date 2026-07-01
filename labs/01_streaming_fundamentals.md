# Lab 01: Streaming Fundamentals

## Goal

Understand how real-time ML systems consume a live event stream.

## Architecture

```
TrafficSimulator → EventStore → WebSocket → Dashboard
                      ↓
               FeaturePipeline (every 5s)
                      ↓
                 ModelRegistry → Predictions WebSocket
```

## Steps

1. **Start the server**
   ```bash
   pip install -e .
   traffic-lab serve
   ```
   Open http://localhost:8000

2. **Watch the live feed** — each row is a simulated HTTP request with latency, status code, endpoint, etc.

3. **Switch scenarios** using the dropdown:
   - `baseline` — normal traffic
   - `spike` — periodic 10× load burst
   - `ddos` — sustained attack pattern (high RPS, bot traffic)
   - `drift` — gradual latency increase
   - `cascading_failure` — errors then latency collapse

4. **Open two browser tabs** — one on the dashboard, one hitting the API:
   ```bash
   curl http://localhost:8000/api/metrics
   curl http://localhost:8000/api/events/recent?limit=5
   ```

5. **Connect to WebSockets manually** (optional):
   ```bash
   pip install websocat
   websocat ws://localhost:8000/ws/events
   ```

## Questions to answer

- What is the difference between **raw events** and **features**?
- Why do we batch events into 30-second windows instead of scoring each request?
- What happens to subscriber count in `/api/metrics` when you open/close the dashboard?

## Stretch goals

- Add a new endpoint `/api/search/v2` to the simulator and observe entropy changes
- Log events to a file and estimate storage cost per million events
- Draw a sequence diagram for the WebSocket broadcast path

## Next

→ [Lab 02: Feature Engineering](02_feature_engineering.md)
