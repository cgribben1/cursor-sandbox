from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from traffic_ml_lab.ml.models import ModelRegistry
from traffic_ml_lab.pipeline.feature_store import EventStore, FeaturePipeline
from traffic_ml_lab.schemas import (
    PredictionResult,
    ScenarioName,
    SimulatorConfig,
    SystemMetrics,
    TrafficEvent,
    WindowFeatures,
)
from traffic_ml_lab.simulator.traffic_generator import TrafficSimulator

STATIC_DIR = Path(__file__).resolve().parent / "dashboard" / "static"


class AppState:
    def __init__(self) -> None:
        self.store = EventStore()
        self.pipeline = FeaturePipeline(window_seconds=30)
        self.registry = ModelRegistry()
        self.simulator = TrafficSimulator()
        self.subscribers: set[WebSocket] = set()
        self.prediction_subscribers: set[WebSocket] = set()
        self.recent_predictions: list[PredictionResult] = []
        self._sim_task: asyncio.Task | None = None
        self._feature_task: asyncio.Task | None = None

    async def broadcast(self, event: TrafficEvent) -> None:
        payload = json.dumps({"type": "event", "data": event.model_dump(mode="json")})
        dead: list[WebSocket] = []
        for ws in self.subscribers:
            try:
                await ws.send_text(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.subscribers.discard(ws)

    async def broadcast_prediction(self, prediction: PredictionResult) -> None:
        self.recent_predictions.append(prediction)
        self.recent_predictions = self.recent_predictions[-200:]
        payload = json.dumps(
            {"type": "prediction", "data": prediction.model_dump(mode="json")}
        )
        dead: list[WebSocket] = []
        for ws in self.prediction_subscribers:
            try:
                await ws.send_text(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.prediction_subscribers.discard(ws)


state = AppState()


async def run_simulator() -> None:
    async for event in state.simulator.stream():
        state.store.append(event)
        await state.broadcast(event)


async def run_feature_loop() -> None:
    """Compute features + run inference every 5 seconds."""
    while True:
        await asyncio.sleep(5)
        events = state.store.recent(limit=5000)
        features = state.pipeline.compute(events)
        if features:
            prediction = state.registry.predict(features)
            await state.broadcast_prediction(prediction)


@asynccontextmanager
async def lifespan(app: FastAPI):
    state._sim_task = asyncio.create_task(run_simulator())
    state._feature_task = asyncio.create_task(run_feature_loop())
    yield
    state.simulator.stop()
    for task in (state._sim_task, state._feature_task):
        if task:
            task.cancel()


app = FastAPI(
    title="Traffic ML Lab",
    description="Real-time traffic simulation for ML system design practice",
    version="0.1.0",
    lifespan=lifespan,
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
async def dashboard():
    index = STATIC_DIR / "index.html"
    if index.exists():
        return FileResponse(index)
    return {"message": "Dashboard not found — run from project root"}


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/api/metrics", response_model=SystemMetrics)
async def metrics():
    since = datetime.now(timezone.utc) - timedelta(minutes=1)
    return SystemMetrics(
        total_events=state.store.total_events,
        events_last_minute=state.store.count_since(since),
        active_subscribers=len(state.subscribers),
        current_scenario=state.simulator.current_scenario,
        events_per_second_target=state.simulator.config.events_per_second,
        model_loaded=state.registry.is_trained,
        model_name=state.registry.model.name,
    )


@app.get("/api/events/recent")
async def recent_events(limit: int = 50) -> list[dict[str, Any]]:
    return [e.model_dump(mode="json") for e in state.store.recent(limit)]


@app.get("/api/features/latest", response_model=WindowFeatures | None)
async def latest_features():
    events = state.store.recent(limit=5000)
    return state.pipeline.compute(events)


@app.get("/api/predictions/recent")
async def recent_predictions(limit: int = 50) -> list[dict[str, Any]]:
    return [p.model_dump(mode="json") for p in state.recent_predictions[-limit:]]


class ScenarioUpdate(BaseModel):
    scenario: ScenarioName


class RateUpdate(BaseModel):
    events_per_second: float


@app.post("/api/simulator/scenario")
async def set_scenario(body: ScenarioUpdate):
    state.simulator.set_scenario(body.scenario)
    return {"scenario": body.scenario.value}


@app.post("/api/simulator/rate")
async def set_rate(body: RateUpdate):
    state.simulator.set_rate(body.events_per_second)
    return {"events_per_second": state.simulator.config.events_per_second}


@app.post("/api/model/reload")
async def reload_model():
    state.registry.reload()
    return {
        "model_name": state.registry.model.name,
        "model_version": state.registry.model.version,
    }


@app.post("/api/predict", response_model=PredictionResult)
async def predict_now():
    events = state.store.recent(limit=5000)
    features = state.pipeline.compute(events)
    if not features:
        from fastapi import HTTPException

        raise HTTPException(400, "Not enough events for feature window")
    return state.registry.predict(features)


@app.websocket("/ws/events")
async def ws_events(websocket: WebSocket):
    await websocket.accept()
    state.subscribers.add(websocket)
    try:
        # Send recent history on connect
        for event in state.store.recent(30):
            await websocket.send_text(
                json.dumps({"type": "event", "data": event.model_dump(mode="json")})
            )
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        state.subscribers.discard(websocket)


@app.websocket("/ws/predictions")
async def ws_predictions(websocket: WebSocket):
    await websocket.accept()
    state.prediction_subscribers.add(websocket)
    try:
        for pred in state.recent_predictions[-10:]:
            await websocket.send_text(
                json.dumps({"type": "prediction", "data": pred.model_dump(mode="json")})
            )
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        state.prediction_subscribers.discard(websocket)
