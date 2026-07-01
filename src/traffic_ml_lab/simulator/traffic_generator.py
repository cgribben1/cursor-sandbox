from __future__ import annotations

import asyncio
import math
import random
import time
from collections import Counter
from datetime import datetime, timezone
from typing import AsyncIterator

from traffic_ml_lab.schemas import ScenarioName, SimulatorConfig, TrafficEvent

# Endpoint latency baselines (ms) — checkout is slowest
ENDPOINT_LATENCY: dict[str, tuple[float, float]] = {
    "/api/health": (5, 15),
    "/api/search": (20, 80),
    "/api/product": (30, 100),
    "/api/recommendations": (50, 200),
    "/api/cart": (40, 120),
    "/api/checkout": (80, 300),
}

ANOMALY_SCENARIOS = {
    ScenarioName.SPIKE,
    ScenarioName.DDOS,
    ScenarioName.CASCADING_FAILURE,
}


class TrafficSimulator:
    """Generates realistic HTTP traffic with injectable anomaly scenarios."""

    def __init__(self, config: SimulatorConfig | None = None) -> None:
        self.config = config or SimulatorConfig()
        self._running = False
        self._scenario_start = time.monotonic()
        self._user_pool = [f"user_{i:05d}" for i in range(500)]
        self._bot_pool = [f"bot_{i:04d}" for i in range(50)]

    @property
    def current_scenario(self) -> ScenarioName:
        return self.config.scenario

    def set_scenario(self, scenario: ScenarioName) -> None:
        self.config.scenario = scenario
        self._scenario_start = time.monotonic()

    def set_rate(self, events_per_second: float) -> None:
        self.config.events_per_second = max(1.0, events_per_second)

    def _scenario_elapsed(self) -> float:
        return time.monotonic() - self._scenario_start

    def _effective_rate(self) -> float:
        base = self.config.events_per_second
        elapsed = self._scenario_elapsed()
        scenario = self.config.scenario

        if scenario == ScenarioName.SPIKE:
            # 10x spike for 30s, then back to normal
            cycle = elapsed % 90
            return base * (10.0 if cycle < 30 else 1.0)

        if scenario == ScenarioName.DDOS:
            # Sustained 20x with bot-heavy traffic
            return base * 20.0

        if scenario == ScenarioName.DRIFT:
            # Gradual 3x increase over 5 minutes
            ramp = min(1.0, elapsed / 300.0)
            return base * (1.0 + 2.0 * ramp)

        if scenario == ScenarioName.CASCADING_FAILURE:
            # Normal → errors spike → latency spike
            if elapsed < 60:
                return base
            if elapsed < 120:
                return base * 1.5
            return base * 0.5

        if scenario == ScenarioName.MIXED:
            # Rotate through scenarios every 2 minutes
            scenarios = [
                ScenarioName.BASELINE,
                ScenarioName.SPIKE,
                ScenarioName.DDOS,
                ScenarioName.DRIFT,
                ScenarioName.CASCADING_FAILURE,
            ]
            idx = int(elapsed / 120) % len(scenarios)
            saved = self.config.scenario
            self.config.scenario = scenarios[idx]
            rate = self._effective_rate()
            self.config.scenario = saved
            return rate

        return base

    def _pick_endpoint(self) -> str:
        weights = [1.0] * len(self.config.endpoints)
        if self.config.scenario == ScenarioName.DDOS:
            # Attackers hammer search + health
            for i, ep in enumerate(self.config.endpoints):
                if ep in ("/api/search", "/api/health"):
                    weights[i] = 8.0
        return random.choices(self.config.endpoints, weights=weights, k=1)[0]

    def _is_bot_traffic(self) -> bool:
        if self.config.scenario == ScenarioName.DDOS:
            return random.random() < 0.85
        return random.random() < 0.05

    def _generate_status_and_latency(
        self, endpoint: str, is_bot: bool
    ) -> tuple[int, float]:
        lo, hi = ENDPOINT_LATENCY.get(endpoint, (30, 100))
        latency = random.uniform(lo, hi)
        status = 200

        elapsed = self._scenario_elapsed()
        scenario = self.config.scenario

        if scenario == ScenarioName.SPIKE and elapsed % 90 < 30:
            latency *= random.uniform(2.0, 5.0)
            if random.random() < 0.08:
                status = random.choice([500, 502, 503])

        elif scenario == ScenarioName.DDOS:
            latency *= random.uniform(3.0, 8.0)
            if is_bot:
                status = random.choice([200, 200, 429, 403])
            elif random.random() < 0.15:
                status = random.choice([500, 502, 503, 504])

        elif scenario == ScenarioName.DRIFT:
            ramp = min(1.0, elapsed / 300.0)
            latency *= 1.0 + 2.0 * ramp
            if random.random() < 0.03 * ramp:
                status = 500

        elif scenario == ScenarioName.CASCADING_FAILURE:
            if elapsed >= 60:
                latency *= random.uniform(2.0, 6.0)
            if elapsed >= 90:
                if random.random() < 0.25:
                    status = random.choice([500, 502, 503])
            if elapsed >= 150:
                latency *= 2.0

        elif scenario == ScenarioName.MIXED:
            pass  # handled via rate; status/latency use active sub-scenario timing

        return status, round(latency, 2)

    def generate_event(self) -> TrafficEvent:
        endpoint = self._pick_endpoint()
        is_bot = self._is_bot_traffic()
        user_id = random.choice(self._bot_pool if is_bot else self._user_pool)
        status, latency = self._generate_status_and_latency(endpoint, is_bot)

        return TrafficEvent(
            endpoint=endpoint,
            method=random.choice(["GET", "GET", "GET", "POST", "PUT"]),
            status_code=status,
            latency_ms=latency,
            user_id=user_id,
            region=random.choice(self.config.regions),
            session_id=f"sess_{user_id}_{random.randint(1, 20)}",
            bytes_out=random.randint(200, 8000),
            is_bot=is_bot,
            scenario=self.config.scenario,
        )

    async def stream(self) -> AsyncIterator[TrafficEvent]:
        """Yield events at the configured rate, adapting to scenario."""
        self._running = True
        while self._running:
            rate = self._effective_rate()
            interval = 1.0 / rate if rate > 0 else 1.0
            yield self.generate_event()
            await asyncio.sleep(interval)

    def stop(self) -> None:
        self._running = False


def compute_endpoint_entropy(endpoints: list[str]) -> float:
    if not endpoints:
        return 0.0
    counts = Counter(endpoints)
    total = len(endpoints)
    entropy = 0.0
    for count in counts.values():
        p = count / total
        if p > 0:
            entropy -= p * math.log2(p)
    return round(entropy, 4)
