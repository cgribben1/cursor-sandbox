from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


class ScenarioName(str, Enum):
    BASELINE = "baseline"
    SPIKE = "spike"
    DDOS = "ddos"
    DRIFT = "drift"
    CASCADING_FAILURE = "cascading_failure"
    MIXED = "mixed"


class TrafficEvent(BaseModel):
    """A single simulated HTTP request event."""

    event_id: str = Field(default_factory=lambda: str(uuid4()))
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    endpoint: str
    method: str
    status_code: int
    latency_ms: float
    user_id: str
    region: str
    session_id: str
    bytes_out: int = 0
    is_bot: bool = False
    scenario: ScenarioName = ScenarioName.BASELINE
    metadata: dict[str, Any] = Field(default_factory=dict)


class WindowFeatures(BaseModel):
    """Aggregated features over a sliding time window — ML-ready."""

    window_start: datetime
    window_end: datetime
    window_seconds: int
    requests_per_second: float
    error_rate: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    unique_users: int
    unique_sessions: int
    bot_ratio: float
    top_endpoint: str
    endpoint_entropy: float
    status_4xx_count: int
    # Ground-truth label for training (simulator knows the scenario)
    label_anomaly: bool = False
    label_scenario: ScenarioName = ScenarioName.BASELINE


class PredictionResult(BaseModel):
    window_end: datetime
    is_anomaly: bool
    anomaly_score: float
    model_name: str
    model_version: str
    features: WindowFeatures
    explanation: dict[str, Any] = Field(default_factory=dict)


class SimulatorConfig(BaseModel):
    events_per_second: float = 25.0
    scenario: ScenarioName = ScenarioName.BASELINE
    regions: list[str] = Field(
        default_factory=lambda: ["us-east", "us-west", "eu-west", "ap-south"]
    )
    endpoints: list[str] = Field(
        default_factory=lambda: [
            "/api/search",
            "/api/product",
            "/api/cart",
            "/api/checkout",
            "/api/recommendations",
            "/api/health",
        ]
    )


class SystemMetrics(BaseModel):
    total_events: int
    events_last_minute: int
    active_subscribers: int
    current_scenario: ScenarioName
    events_per_second_target: float
    model_loaded: bool
    model_name: str | None = None
