import pytest
from datetime import datetime, timezone

from traffic_ml_lab.ml.models import ZScoreModel
from traffic_ml_lab.pipeline.feature_store import FeaturePipeline
from traffic_ml_lab.schemas import ScenarioName, SimulatorConfig, TrafficEvent, WindowFeatures
from traffic_ml_lab.simulator.traffic_generator import TrafficSimulator, compute_endpoint_entropy


def _make_event(**kwargs) -> TrafficEvent:
    defaults = dict(
        endpoint="/api/search",
        method="GET",
        status_code=200,
        latency_ms=50.0,
        user_id="user_00001",
        region="us-east",
        session_id="sess_1",
        scenario=ScenarioName.BASELINE,
    )
    defaults.update(kwargs)
    return TrafficEvent(**defaults)


def test_simulator_generates_valid_events():
    sim = TrafficSimulator(SimulatorConfig(events_per_second=10))
    event = sim.generate_event()
    assert event.endpoint.startswith("/api/")
    assert event.latency_ms > 0


def test_ddos_scenario_high_bot_ratio():
    sim = TrafficSimulator(SimulatorConfig(scenario=ScenarioName.DDOS))
    bots = sum(sim.generate_event().is_bot for _ in range(200))
    assert bots > 100


def test_feature_pipeline_computes_window():
    pipeline = FeaturePipeline(window_seconds=30)
    now = datetime.now(timezone.utc)
    events = [
        _make_event(latency_ms=float(i), timestamp=now) for i in range(50)
    ]
    features = pipeline.compute(events, window_end=now)
    assert features is not None
    assert features.requests_per_second > 0
    assert features.p50_latency_ms <= features.p95_latency_ms


def test_zscore_detects_spike():
    model = ZScoreModel(threshold=2.0)
    normal = WindowFeatures(
        window_start=datetime.now(timezone.utc),
        window_end=datetime.now(timezone.utc),
        window_seconds=30,
        requests_per_second=25.0,
        error_rate=0.02,
        p50_latency_ms=50,
        p95_latency_ms=100,
        p99_latency_ms=150,
        unique_users=40,
        unique_sessions=50,
        bot_ratio=0.05,
        top_endpoint="/api/search",
        endpoint_entropy=2.0,
        status_5xx_count=1,
        status_4xx_count=2,
    )
    assert not model.predict(normal).is_anomaly

    spike = normal.model_copy(update={"requests_per_second": 250.0, "error_rate": 0.3})
    assert model.predict(spike).is_anomaly


def test_endpoint_entropy():
    assert compute_endpoint_entropy(["/a", "/a", "/b"]) > 0
    assert compute_endpoint_entropy([]) == 0.0


@pytest.mark.asyncio
async def test_simulator_stream_yields_events():
    sim = TrafficSimulator(SimulatorConfig(events_per_second=100))
    count = 0
    async for _ in sim.stream():
        count += 1
        if count >= 5:
            sim.stop()
            break
    assert count == 5
