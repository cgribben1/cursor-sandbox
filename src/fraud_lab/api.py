from __future__ import annotations

import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from fraud_lab.feast_integration import FEATURE_REPO, fetch_features_feast
from fraud_lab.feature_store import (
    DEFAULT_REDIS_URL,
    fetch_features_hybrid,
    fetch_features_offline_redis,
    fetch_features_redis,
    redis_client,
)
from fraud_lab.ieee import load_meta
from fraud_lab.model import SklearnFraudModel
from fraud_lab.storage import DEFAULT_DB_PATH, connect, fetch_features_db
from fraud_lab.stream_state import StreamState

FeatureSource = Literal["db", "redis", "feast", "hybrid"]


class ScoreRequest(BaseModel):
    transaction_id: int


class ScoreResponse(BaseModel):
    transaction_id: int
    fraud_probability: float
    action: str
    model_name: str
    feature_source: str
    fetch_latency_ms: float = Field(description="Time to load features from DB, Redis, or Feast")
    predict_latency_ms: float = Field(description="Time for model inference only")
    total_latency_ms: float


class HealthResponse(BaseModel):
    status: str
    feature_source: str
    model_loaded: bool


class AppState:
    model: SklearnFraudModel | None = None
    feature_columns: list[str] = []
    feature_source: FeatureSource = "db"
    db_path: Path = DEFAULT_DB_PATH
    redis_url: str = DEFAULT_REDIS_URL
    feast_repo: Path = FEATURE_REPO
    redis = None
    stream_state: StreamState | None = None


state = AppState()


def create_app(
    *,
    model_path: Path,
    feature_source: FeatureSource = "db",
    db_path: Path = DEFAULT_DB_PATH,
    redis_url: str = DEFAULT_REDIS_URL,
    feast_repo: Path = FEATURE_REPO,
    prepared_path: Path | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state.model = SklearnFraudModel.load(model_path)
        state.feature_source = feature_source
        state.db_path = db_path
        state.redis_url = redis_url
        state.feast_repo = feast_repo

        if prepared_path and prepared_path.exists():
            meta = load_meta(prepared_path)
            state.feature_columns = meta["feature_columns"]
        else:
            state.feature_columns = state.model.feature_columns

        if feature_source in {"redis", "hybrid"}:
            state.redis = redis_client(redis_url)
        else:
            state.redis = None

        if feature_source == "hybrid":
            state.stream_state = StreamState(redis_url=redis_url)
        else:
            state.stream_state = None

        yield

        state.redis = None
        state.stream_state = None
        state.model = None

    app = FastAPI(title="Fraud Lab API", lifespan=lifespan)

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            feature_source=state.feature_source,
            model_loaded=state.model is not None,
        )

    @app.post("/score", response_model=ScoreResponse)
    def score(req: ScoreRequest) -> ScoreResponse:
        if state.model is None:
            raise HTTPException(503, "Model not loaded")

        try:
            if state.feature_source == "db":
                conn = connect(state.db_path)
                try:
                    features, fetch_ms = fetch_features_db(
                        conn,
                        req.transaction_id,
                        state.feature_columns,
                    )
                finally:
                    conn.close()
            elif state.feature_source == "hybrid":
                assert state.redis is not None and state.stream_state is not None
                features, fetch_ms = fetch_features_hybrid(
                    state.redis,
                    state.stream_state.stream_redis,
                    req.transaction_id,
                    state.feature_columns,
                )
            elif state.feature_source == "feast":
                features, fetch_ms = fetch_features_feast(
                    req.transaction_id,
                    state.feature_columns,
                    repo_path=state.feast_repo,
                )
            else:
                assert state.redis is not None
                features, fetch_ms = fetch_features_redis(
                    state.redis,
                    req.transaction_id,
                    state.feature_columns,
                )
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

        predict_start = time.perf_counter()
        row = pd.Series(features)
        score_result = state.model.predict_row(row)
        predict_ms = (time.perf_counter() - predict_start) * 1000

        return ScoreResponse(
            transaction_id=req.transaction_id,
            fraud_probability=score_result.fraud_probability,
            action=score_result.action,
            model_name=score_result.model_name,
            feature_source=state.feature_source,
            fetch_latency_ms=round(fetch_ms, 3),
            predict_latency_ms=round(predict_ms, 3),
            total_latency_ms=round(fetch_ms + predict_ms, 3),
        )

    return app


def make_app_from_env() -> FastAPI:
    import os

    return create_app(
        model_path=Path(os.environ.get("FRAUD_MODEL_PATH", "models/fraud_model.joblib")),
        feature_source=os.environ.get("FRAUD_FEATURE_SOURCE", "db"),  # type: ignore[arg-type]
        db_path=Path(os.environ.get("FRAUD_DB_PATH", str(DEFAULT_DB_PATH))),
        redis_url=os.environ.get("FRAUD_REDIS_URL", DEFAULT_REDIS_URL),
        feast_repo=Path(os.environ.get("FRAUD_FEAST_REPO", str(FEATURE_REPO))),
        prepared_path=Path(os.environ.get("FRAUD_PREPARED_PATH", "data/ieee/prepared.csv")),
    )


app = make_app_from_env()
