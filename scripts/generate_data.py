#!/usr/bin/env python3
"""Generate labeled training data by running all scenarios sequentially."""

from __future__ import annotations

import argparse
import asyncio
import time
from datetime import datetime, timezone
from pathlib import Path

from traffic_ml_lab.pipeline.feature_store import EventStore, FeaturePipeline
from traffic_ml_lab.schemas import ScenarioName, SimulatorConfig
from traffic_ml_lab.simulator.traffic_generator import TrafficSimulator

SCENARIOS = [
    (ScenarioName.BASELINE, 120),
    (ScenarioName.SPIKE, 120),
    (ScenarioName.DDOS, 90),
    (ScenarioName.DRIFT, 180),
    (ScenarioName.CASCADING_FAILURE, 180),
    (ScenarioName.BASELINE, 60),
]


async def generate(minutes: int, output: str, rate: float) -> None:
    db_path = Path(output)
    if db_path.exists():
        db_path.unlink()

    store = EventStore(db_path=db_path)
    pipeline = FeaturePipeline(window_seconds=30)
    config = SimulatorConfig(events_per_second=rate)
    sim = TrafficSimulator(config)

    print(f"Generating ~{minutes} min of traffic into {db_path}")
    deadline = time.monotonic() + minutes * 60
    scenario_idx = 0
    scenario_start = time.monotonic()
    current_scenario, scenario_duration = SCENARIOS[0]
    sim.set_scenario(current_scenario)

    feature_rows: list[dict] = []
    window_tick = time.monotonic()

    async for event in sim.stream():
        store.append(event)

        if time.monotonic() - scenario_start >= scenario_duration:
            scenario_idx = (scenario_idx + 1) % len(SCENARIOS)
            current_scenario, scenario_duration = SCENARIOS[scenario_idx]
            sim.set_scenario(current_scenario)
            scenario_start = time.monotonic()
            print(f"  → scenario: {current_scenario.value}")

        if time.monotonic() - window_tick >= 5:
            events = store.recent(5000)
            features = pipeline.compute(events)
            if features:
                row = features.model_dump()
                row["timestamp"] = datetime.now(timezone.utc).isoformat()
                feature_rows.append(row)
            window_tick = time.monotonic()

        if time.monotonic() >= deadline:
            break

    sim.stop()

    # Save feature windows as JSONL for easy inspection
    features_path = db_path.parent / "feature_windows.jsonl"
    features_path.parent.mkdir(parents=True, exist_ok=True)
    import json

    with open(features_path, "w") as f:
        for row in feature_rows:
            f.write(json.dumps(row, default=str) + "\n")

    print(f"Done: {store.total_events} events, {len(feature_rows)} feature windows")
    print(f"  events DB: {db_path}")
    print(f"  features:  {features_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--minutes", type=int, default=10)
    parser.add_argument("--output", default="data/training_events.db")
    parser.add_argument("--rate", type=float, default=40.0)
    args = parser.parse_args()
    asyncio.run(generate(args.minutes, args.output, args.rate))


if __name__ == "__main__":
    main()
