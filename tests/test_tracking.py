import json

import numpy as np
import pytest

from fraud_lab.metrics import (
    CostConfig,
    build_evaluation_bundle,
    compute_business_metrics,
    compute_model_metrics,
    compute_prediction_distribution,
    actions_from_probs,
)
from fraud_lab.tracking import list_runs, load_run, next_run_id, save_run


def test_model_metrics_include_auc():
    rng = np.random.default_rng(0)
    y = rng.choice([0, 1], 1000, p=[0.95, 0.05])
    probs = rng.random(1000)
    probs[y == 1] += 0.3
    probs = np.clip(probs, 0, 1)

    metrics = compute_model_metrics(y, probs, label="test")
    assert metrics["n"] == 1000
    assert metrics["roc_auc"] is not None
    assert metrics["pr_auc"] is not None
    assert "confusion" in metrics


def test_business_metrics_net_value():
    y = np.array([1, 0, 1, 0])
    probs = np.array([0.8, 0.6, 0.2, 0.1])
    amounts = np.array([100.0, 50.0, 200.0, 30.0])
    actions = actions_from_probs(probs)

    business = compute_business_metrics(y, probs, amounts, actions, CostConfig())
    assert business["fraud_prevented_usd"] == 100.0
    assert business["fraud_missed_usd"] == 200.0
    assert business["review_queue_size"] == 1  # only prob=0.6 is review; 0.8 is block
    assert "net_value_usd" in business


def test_prediction_distribution():
    y = np.array([0, 0, 1, 1])
    probs = np.array([0.1, 0.4, 0.6, 0.9])
    actions = actions_from_probs(probs)

    dist = compute_prediction_distribution(probs, y, actions)
    assert dist["n"] == 4
    assert dist["score_separation"] > 0
    assert sum(dist["actions"].values()) == 4


def test_build_evaluation_bundle():
    y = np.array([0, 1, 0, 1])
    probs = np.array([0.1, 0.8, 0.4, 0.2])
    amounts = np.array([10.0, 100.0, 20.0, 50.0])

    bundle = build_evaluation_bundle(
        y, probs, amounts, wall_clock_seconds=0.5, mode="test"
    )
    assert "model" in bundle
    assert "business" in bundle
    assert "prediction_distribution" in bundle
    assert bundle["system"]["throughput_tps"] == 8.0


def test_save_and_load_run(tmp_path):
    run_dir = save_run(
        name="baseline",
        description="test run",
        notes="unit test",
        config={"estimator": "logistic"},
        train_metrics={"train": {"f1": 0.1}, "test": {"f1": 0.09}},
        evaluation={
            "model": {"f1": 0.09, "pr_auc": 0.2},
            "business": {"net_value_usd": -1000, "review_queue_size": 50},
            "prediction_distribution": {"flagged_rate": 0.5},
            "system": {"throughput_tps": 1000},
        },
        runs_dir=tmp_path,
        run_id="iter-001",
    )
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["run_id"] == "iter-001"
    assert manifest["name"] == "baseline"

    loaded = load_run("iter-001", tmp_path)
    assert loaded["description"] == "test run"
    assert list_runs(tmp_path)[0]["run_id"] == "iter-001"
    assert next_run_id(tmp_path) == "iter-002"


def test_save_run_duplicate_raises(tmp_path):
    kwargs = dict(
        name="baseline",
        config={},
        train_metrics={},
        evaluation={
            "model": {},
            "business": {},
            "prediction_distribution": {},
        },
        runs_dir=tmp_path,
        run_id="iter-001",
    )
    save_run(**kwargs)
    with pytest.raises(FileExistsError):
        save_run(**kwargs)
