from __future__ import annotations

import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_RUNS_DIR = Path("runs")
INDEX_FILE = "index.jsonl"


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug[:40] or "run"


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def next_run_id(runs_dir: Path = DEFAULT_RUNS_DIR) -> str:
    runs_dir.mkdir(parents=True, exist_ok=True)
    existing = list(runs_dir.glob("iter-*"))
    if not existing:
        return "iter-001"
    nums = []
    for path in existing:
        match = re.match(r"iter-(\d+)", path.name)
        if match:
            nums.append(int(match.group(1)))
    return f"iter-{max(nums, default=0) + 1:03d}"


def run_dir(run_id: str, name: str, runs_dir: Path = DEFAULT_RUNS_DIR) -> Path:
    return runs_dir / f"{run_id}-{_slugify(name)}"


def save_run(
    *,
    name: str,
    description: str = "",
    notes: str = "",
    config: dict,
    train_metrics: dict,
    evaluation: dict,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    run_id: str | None = None,
) -> Path:
    run_id = run_id or next_run_id(runs_dir)
    out_dir = run_dir(run_id, name, runs_dir)
    out_dir.mkdir(parents=True, exist_ok=False)

    record = {
        "run_id": run_id,
        "name": name,
        "description": description,
        "notes": notes,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "config": config,
        "train_metrics": train_metrics,
        "evaluation": evaluation,
    }

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(record, indent=2))

    index_path = runs_dir / INDEX_FILE
    summary = {
        "run_id": run_id,
        "name": name,
        "timestamp": record["timestamp"],
        "path": str(out_dir),
        "model": config.get("estimator"),
        "f1": evaluation.get("model", {}).get("f1"),
        "pr_auc": evaluation.get("model", {}).get("pr_auc"),
        "net_value_usd": evaluation.get("business", {}).get("net_value_usd"),
        "review_queue_size": evaluation.get("business", {}).get("review_queue_size"),
    }
    with index_path.open("a") as f:
        f.write(json.dumps(summary) + "\n")

    return out_dir


def list_runs(runs_dir: Path = DEFAULT_RUNS_DIR) -> list[dict]:
    index_path = runs_dir / INDEX_FILE
    if not index_path.exists():
        return []
    runs = []
    for line in index_path.read_text().splitlines():
        if line.strip():
            runs.append(json.loads(line))
    return runs


def load_run(run_id: str, runs_dir: Path = DEFAULT_RUNS_DIR) -> dict:
    matches = list(runs_dir.glob(f"{run_id}-*"))
    if not matches:
        raise FileNotFoundError(f"No run found for id {run_id}")
    manifest = matches[0] / "manifest.json"
    if not manifest.exists():
        raise FileNotFoundError(f"No manifest at {manifest}")
    return json.loads(manifest.read_text())


def compare_runs(run_ids: list[str], runs_dir: Path = DEFAULT_RUNS_DIR) -> list[dict]:
    rows = []
    for run_id in run_ids:
        record = load_run(run_id, runs_dir)
        eval_model = record["evaluation"]["model"]
        business = record["evaluation"]["business"]
        dist = record["evaluation"]["prediction_distribution"]
        system = record["evaluation"].get("system", {})
        rows.append({
            "run_id": record["run_id"],
            "name": record["name"],
            "feature_source": record["config"].get("feature_source"),
            "estimator": record["config"].get("estimator"),
            "f1": eval_model.get("f1"),
            "precision": eval_model.get("precision"),
            "recall": eval_model.get("recall"),
            "pr_auc": eval_model.get("pr_auc"),
            "roc_auc": eval_model.get("roc_auc"),
            "net_value_usd": business.get("net_value_usd"),
            "fraud_prevented_usd": business.get("fraud_prevented_usd"),
            "fraud_missed_usd": business.get("fraud_missed_usd"),
            "review_queue_size": business.get("review_queue_size"),
            "analyst_hours": business.get("analyst_hours"),
            "flagged_rate": dist.get("flagged_rate"),
            "fetch_p50_ms": (system.get("fetch_latency_ms") or {}).get("p50"),
            "total_p50_ms": (system.get("latency_ms") or {}).get("p50"),
            "throughput_tps": system.get("throughput_tps"),
        })
    return rows
