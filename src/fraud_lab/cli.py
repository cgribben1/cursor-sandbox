from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from fraud_lab.feature_store import DEFAULT_REDIS_URL, seed_and_warm
from fraud_lab.ieee import (
    DEFAULT_PREPARED,
    DEFAULT_RAW_DIR,
    download,
    load_meta,
    prepare,
    temporal_split,
)
from fraud_lab.metrics import CostConfig
from fraud_lab.metrics import BLOCK_THRESHOLD, REVIEW_THRESHOLD
from fraud_lab.model import SklearnFraudModel, replay, train_model
from fraud_lab.replay_http import replay_api
from fraud_lab.replay_kafka import run_kafka_replay_session
from fraud_lab.storage import DEFAULT_DB_PATH
from fraud_lab.stream_replay import replay_stream
from fraud_lab.tracking import compare_runs, list_runs, load_run, save_run


def _print_metrics_block(title: str, metrics: dict) -> None:
    print(f"\n{title}")
    print(f"  precision={metrics.get('precision')}  recall={metrics.get('recall')}  "
          f"f1={metrics.get('f1')}")
    if metrics.get("pr_auc") is not None:
        print(f"  pr_auc={metrics.get('pr_auc')}  roc_auc={metrics.get('roc_auc')}")
    if "confusion" in metrics:
        c = metrics["confusion"]
        print(f"  confusion: tp={c['tp']} fp={c['fp']} fn={c['fn']} tn={c['tn']}")


def _print_evaluation_summary(evaluation: dict) -> None:
    _print_metrics_block("Model metrics", evaluation["model"])
    business = evaluation["business"]
    print("\nBusiness outcomes")
    print(f"  fraud_prevented_usd=${business['fraud_prevented_usd']:,.2f}")
    print(f"  fraud_missed_usd=${business['fraud_missed_usd']:,.2f}")
    print(f"  false_review_cost_usd=${business['false_review_cost_usd']:,.2f}")
    print(f"  false_block_cost_usd=${business['false_block_cost_usd']:,.2f}")
    print(f"  net_value_usd=${business['net_value_usd']:,.2f}")
    print(f"  review_queue_size={business['review_queue_size']}")
    print(f"  analyst_hours={business['analyst_hours']}")

    dist = evaluation["prediction_distribution"]
    print("\nPrediction distribution")
    print(f"  flagged_rate={dist['flagged_rate']}")
    print(f"  action_rates={dist['action_rates']}")
    print(f"  score_separation={dist['score_separation']}")
    print(f"  mean_prob_fraud={dist['mean_prob_fraud']}  "
          f"mean_prob_legit={dist['mean_prob_legit']}")

    if "system" in evaluation:
        system = evaluation["system"]
        print("\nSystem metrics")
        print(f"  mode={system.get('mode')}")
        print(f"  feature_source={system.get('feature_source')}")
        print(f"  throughput_tps={system.get('throughput_tps')}")
        print(f"  wall_clock_seconds={system.get('wall_clock_seconds')}")
        if system.get("fetch_latency_ms"):
            print(f"  fetch_latency_ms={system['fetch_latency_ms']}")
        if system.get("predict_latency_ms"):
            print(f"  predict_latency_ms={system['predict_latency_ms']}")
        if system.get("latency_ms"):
            print(f"  total_latency_ms={system['latency_ms']}")


def _cost_config_from_args(args: argparse.Namespace) -> CostConfig:
    return CostConfig(
        review_cost_usd=args.review_cost,
        block_legit_cost_usd=args.block_fp_cost,
        analyst_minutes_per_review=args.analyst_minutes,
        fraud_loss_multiplier=args.fraud_loss_multiplier,
        fraud_saved_multiplier=args.fraud_saved_multiplier,
    )


def _run_replay(args: argparse.Namespace, model: SklearnFraudModel, prepared: Path, meta: dict):
    costs = _cost_config_from_args(args)

    if getattr(args, "target", "batch") == "api":
        import subprocess
        import time as time_mod

        port = args.api_port
        api_url = f"http://127.0.0.1:{port}"
        env = {
            **__import__("os").environ,
            "FRAUD_MODEL_PATH": str(Path(getattr(args, "output", None) or args.model)),
            "FRAUD_FEATURE_SOURCE": args.feature_source,
            "FRAUD_DB_PATH": str(Path(args.db_path)),
            "FRAUD_REDIS_URL": args.redis_url,
            "FRAUD_PREPARED_PATH": str(prepared),
        }
        proc = subprocess.Popen(
            [
                sys.executable, "-m", "uvicorn",
                "fraud_lab.api:app",
                "--host", "127.0.0.1",
                "--port", str(port),
                "--log-level", "warning",
            ],
            env=env,
        )
        try:
            for _ in range(50):
                try:
                    import httpx
                    if httpx.get(f"{api_url}/health", timeout=1.0).status_code == 200:
                        break
                except Exception:
                    time_mod.sleep(0.2)
            else:
                print("API failed to start")
                sys.exit(1)

            return replay_api(
                api_url=api_url,
                prepared_path=prepared,
                model=model,
                train_frac=args.train_frac,
                limit=args.limit,
                log_every=args.log_every,
                costs=costs,
            )
        finally:
            proc.terminate()
            proc.wait(timeout=5)

    if getattr(args, "target", "batch") == "kafka":
        import subprocess
        import time as time_mod

        port = args.api_port
        api_url = f"http://127.0.0.1:{port}"
        env = {
            **__import__("os").environ,
            "FRAUD_MODEL_PATH": str(Path(getattr(args, "output", None) or args.model)),
            "FRAUD_FEATURE_SOURCE": "hybrid",
            "FRAUD_DB_PATH": str(Path(args.db_path)),
            "FRAUD_REDIS_URL": args.redis_url,
            "FRAUD_PREPARED_PATH": str(prepared),
        }
        proc = subprocess.Popen(
            [
                sys.executable, "-m", "uvicorn",
                "fraud_lab.api:app",
                "--host", "127.0.0.1",
                "--port", str(port),
                "--log-level", "warning",
            ],
            env=env,
        )
        try:
            for _ in range(50):
                try:
                    import httpx
                    if httpx.get(f"{api_url}/health", timeout=1.0).status_code == 200:
                        break
                except Exception:
                    time_mod.sleep(0.2)
            else:
                print("API failed to start")
                sys.exit(1)

            return run_kafka_replay_session(
                prepared_path=prepared,
                model=model,
                db_path=Path(args.db_path),
                redis_url=args.redis_url,
                api_url=api_url,
                train_frac=args.train_frac,
                limit=args.limit,
                log_every=args.log_every,
                costs=costs,
                rate=args.rate,
                use_memory_bus=args.memory_bus,
                kafka_bootstrap=args.kafka_bootstrap,
                holdout_only=True,
            )
        finally:
            proc.terminate()
            proc.wait(timeout=5)

    if getattr(args, "target", "batch") == "stream":
        df = pd.read_csv(prepared)
        train_df, holdout = temporal_split(
            df, train_frac=args.train_frac, time_col=meta["time_col"]
        )
        print(
            f"Streaming {len(holdout if not args.limit else holdout.head(args.limit))} "
            f"holdout events (online Redis velocity)"
        )
        return replay_stream(
            model,
            prepared,
            train_frac=args.train_frac,
            limit=args.limit,
            log_every=args.log_every,
            costs=costs,
            redis_url=args.redis_url,
            rate=args.rate,
        )

    df = pd.read_csv(prepared)
    _, replay_df = temporal_split(
        df, train_frac=args.train_frac, time_col=meta["time_col"]
    )
    print(
        f"Replaying {len(replay_df)} transactions "
        f"(after {meta['time_col']} split) at {args.rate or 'max'} txns/sec"
    )
    return replay(
        model,
        replay_df,
        label_col=meta["label_col"],
        rate=args.rate,
        limit=args.limit,
        log_every=args.log_every,
        costs=costs,
        measure_latency=args.measure_latency,
    )


def cmd_seed_db(args: argparse.Namespace) -> None:
    info = seed_and_warm(
        prepared_path=Path(args.input),
        db_path=Path(args.db_path),
        redis_url=args.redis_url,
        holdout_only=args.holdout_only,
        train_frac=args.train_frac,
    )
    print(f"Seeded SQLite → {info['db_path']} ({info['rows']} rows, {info['cards']} cards)")
    print("  Offline features only — velocity excluded from DB/Redis preload")
    if info.get("parquet"):
        print(f"Feast parquet → {info['parquet']}")
    if info.get("materialized"):
        print("Feast materialized → Redis online store (legacy feast mode)")
    print(f"Offline Redis warm → {info['redis_url']} ({info['warmed']} keys)")


def cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn
    from fraud_lab.api import create_app

    app = create_app(
        model_path=Path(args.model),
        feature_source=args.feature_source,
        db_path=Path(args.db_path),
        redis_url=args.redis_url,
        prepared_path=Path(args.input),
    )
    print(f"Serving on :{args.port} — feature_source={args.feature_source}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


def cmd_stream_consumer(args: argparse.Namespace) -> None:
    from fraud_lab.kafka_events import create_event_bus, run_stream_consumer
    from fraud_lab.stream_state import StreamState

    bus = create_event_bus(args.kafka_bootstrap, use_memory=args.memory_bus)
    state = StreamState(redis_url=args.redis_url)
    print(
        f"Stream consumer running — topic={args.topic} "
        f"bus={'memory' if args.memory_bus else args.kafka_bootstrap}"
    )
    run_stream_consumer(bus, state, topic=args.topic)


def cmd_stream_warm(args: argparse.Namespace) -> None:
    from fraud_lab.stream_state import StreamState

    prepared = Path(args.input)
    meta = load_meta(prepared)
    df = pd.read_csv(prepared)
    train_df, _ = temporal_split(
        df, train_frac=args.train_frac, time_col=meta["time_col"]
    )
    state = StreamState(redis_url=args.redis_url)
    if args.reset:
        state.reset()
    n = state.warm_from_dataframe(train_df, time_col=meta["time_col"])
    print(f"Stream state warmed from {n} train rows (Redis DB {1})")


def cmd_download(args: argparse.Namespace) -> None:
    download(Path(args.output))


def cmd_prepare(args: argparse.Namespace) -> None:
    prepare(
        raw_dir=Path(args.input),
        output=Path(args.output),
        sample=args.sample,
        train_frac=args.train_frac,
    )


def cmd_train(args: argparse.Namespace) -> None:
    path = Path(args.input)
    if not path.exists():
        print(f"No data at {path}. Run: fraud-lab download && fraud-lab prepare")
        sys.exit(1)

    df = pd.read_csv(path)
    meta = load_meta(path)
    model, metrics = train_model(
        df,
        feature_columns=meta["feature_columns"],
        label_col=meta["label_col"],
        estimator=args.model,
        train_frac=args.train_frac,
        time_col=meta["time_col"],
        review_threshold=args.review_threshold,
        block_threshold=args.block_threshold,
    )

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(out)
    print(f"Saved model → {out}")
    for split_name, m in metrics.items():
        extra = f" (n={m['n']})" if "n" in m else ""
        print(
            f"  {split_name}: precision={m['precision']} "
            f"recall={m['recall']} f1={m['f1']}{extra}"
        )


def cmd_replay(args: argparse.Namespace) -> None:
    prepared = Path(args.input)
    model_path = Path(args.model)

    if not prepared.exists():
        print(f"No prepared data at {prepared}. Run: fraud-lab prepare")
        sys.exit(1)
    if not model_path.exists():
        print(f"No model at {model_path}. Run: fraud-lab train")
        sys.exit(1)
    if args.target in ("api", "kafka") and args.target == "api" and not Path(args.db_path).exists():
        print("Database not found. Run: fraud-lab seed-db")
        sys.exit(1)

    meta = load_meta(prepared)
    model = SklearnFraudModel.load(model_path)

    results = _run_replay(args, model, prepared, meta)

    print("\nReplay results:")
    print(f"  scored:    {results['n']}")
    print(f"  precision: {results['precision']}")
    print(f"  recall:    {results['recall']}")
    print(f"  f1:        {results['f1']}")
    print(f"  actions:   {results['actions']}")
    if "evaluation" in results:
        _print_evaluation_summary(results["evaluation"])


def cmd_iterate(args: argparse.Namespace) -> None:
    """Train, replay on holdout, and record a full iteration manifest."""
    prepared = Path(args.input)
    if not prepared.exists():
        print(f"No data at {prepared}. Run: fraud-lab download && fraud-lab prepare")
        sys.exit(1)

    df = pd.read_csv(prepared)
    meta = load_meta(prepared)
    costs = _cost_config_from_args(args)

    model, train_metrics = train_model(
        df,
        feature_columns=meta["feature_columns"],
        label_col=meta["label_col"],
        estimator=args.model,
        train_frac=args.train_frac,
        time_col=meta["time_col"],
        review_threshold=args.review_threshold,
        block_threshold=args.block_threshold,
    )

    model_path = Path(args.output)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)
    print(f"Saved model → {model_path}")

    if args.target in ("api", "kafka") and args.target == "api" and not Path(args.db_path).exists():
        print("Database not found. Run: fraud-lab seed-db")
        sys.exit(1)

    print(f"Replaying holdout ({args.target} mode)...")
    replay_results = _run_replay(args, model, prepared, meta)

    config = {
        "estimator": args.model,
        "train_frac": args.train_frac,
        "review_threshold": args.review_threshold,
        "block_threshold": args.block_threshold,
        "feature_count": len(meta["feature_columns"]),
        "feature_columns": meta["feature_columns"],
        "prepared_path": str(prepared),
        "model_path": str(model_path),
        "replay_limit": args.limit,
        "replay_target": args.target,
        "feature_source": (
            "stream"
            if args.target == "stream"
            else (
                "hybrid"
                if args.target == "kafka"
                else (args.feature_source if args.target == "api" else "batch")
            )
        ),
        "cost_config": costs.__dict__,
    }

    run_path = save_run(
        name=args.name,
        description=args.description,
        notes=args.notes,
        config=config,
        train_metrics=train_metrics,
        evaluation=replay_results["evaluation"],
        runs_dir=Path(args.runs_dir),
    )

    print(f"\nRecorded iteration → {run_path / 'manifest.json'}")
    _print_evaluation_summary(replay_results["evaluation"])


def cmd_runs_list(args: argparse.Namespace) -> None:
    runs = list_runs(Path(args.runs_dir))
    if not runs:
        print("No recorded runs yet. Use: fraud-lab iterate --name <name>")
        return
    print(f"{'ID':<10} {'NAME':<24} {'F1':>6} {'PR-AUC':>8} {'NET $':>12} {'REVIEWS':>10}")
    for run in runs:
        print(
            f"{run['run_id']:<10} {run['name'][:24]:<24} "
            f"{run.get('f1') or '-':>6} "
            f"{run.get('pr_auc') or '-':>8} "
            f"{run.get('net_value_usd') or '-':>12} "
            f"{run.get('review_queue_size') or '-':>10}"
        )


def cmd_runs_show(args: argparse.Namespace) -> None:
    record = load_run(args.run_id, Path(args.runs_dir))
    if args.json:
        print(json.dumps(record, indent=2))
    else:
        print(f"Run {record['run_id']}: {record['name']}")
        print(f"  {record['description']}")
        print(f"  recorded: {record['timestamp']}")
        _print_evaluation_summary(record["evaluation"])
        if record.get("notes"):
            print(f"\nNotes: {record['notes']}")


def cmd_runs_compare(args: argparse.Namespace) -> None:
    rows = compare_runs(args.run_ids, Path(args.runs_dir))
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    headers = [
        "run_id", "name", "feature_source", "f1", "pr_auc",
        "fetch_p50_ms", "total_p50_ms", "throughput_tps", "net_value_usd",
    ]
    print("  ".join(f"{h:>18}" for h in headers))
    for row in rows:
        print("  ".join(f"{str(row.get(h, '-')):>18}" for h in headers))


def cmd_score(args: argparse.Namespace) -> None:
    model_path = Path(args.model)
    prepared = Path(args.input)

    if not model_path.exists():
        print(f"No model at {model_path}. Run: fraud-lab train")
        sys.exit(1)
    if not prepared.exists():
        print(f"No prepared data at {prepared}. Run: fraud-lab prepare")
        sys.exit(1)

    model = SklearnFraudModel.load(model_path)
    df = pd.read_csv(prepared)
    row = df.sample(1, random_state=args.seed).iloc[0]
    score = model.predict_row(row)
    actual = bool(row.get("isFraud", 0))
    amount = row.get("TransactionAmt", 0)
    print(f"Transaction {score.transaction_id}: ${amount:.2f} | fraud={actual}")
    print(
        f"  → P(fraud)={score.fraud_probability}  "
        f"action={score.action}  model={score.model_name}"
    )


def _add_cost_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--review-cost", type=float, default=5.0,
                        help="USD cost per analyst review")
    parser.add_argument("--block-fp-cost", type=float, default=50.0,
                        help="USD cost for blocking a legitimate transaction")
    parser.add_argument("--analyst-minutes", type=float, default=3.0,
                        help="Analyst minutes per review")
    parser.add_argument("--fraud-loss-multiplier", type=float, default=1.0,
                        help="FN cost = txn amount × multiplier")
    parser.add_argument("--fraud-saved-multiplier", type=float, default=1.0,
                        help="TP benefit = txn amount × multiplier")


def _add_threshold_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--review-threshold", type=float, default=REVIEW_THRESHOLD)
    parser.add_argument("--block-threshold", type=float, default=BLOCK_THRESHOLD)


def _add_kafka_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--kafka-bootstrap",
        default="localhost:19092",
        help="Kafka/Redpanda bootstrap servers",
    )
    parser.add_argument(
        "--memory-bus",
        action="store_true",
        help="Use in-memory bus instead of Kafka (dev/tests)",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="E-commerce fraud detection lab")
    sub = parser.add_subparsers(dest="command", required=True)

    seed = sub.add_parser("seed-db", help="Load holdout data into SQLite and warm Redis")
    seed.add_argument("-i", "--input", default=str(DEFAULT_PREPARED))
    seed.add_argument("--db-path", default=str(DEFAULT_DB_PATH))
    seed.add_argument("--redis-url", default=DEFAULT_REDIS_URL)
    seed.add_argument("--holdout-only", action="store_true",
                      help="Only seed holdout rows (default: full dataset for card stats)")
    seed.add_argument("--train-frac", type=float, default=0.7)
    seed.set_defaults(func=cmd_seed_db)

    srv = sub.add_parser("serve", help="Run scoring API")
    srv.add_argument("-m", "--model", default="models/fraud_model.joblib")
    srv.add_argument("-i", "--input", default=str(DEFAULT_PREPARED))
    srv.add_argument(
        "--feature-source",
        choices=["db", "redis", "feast", "hybrid"],
        default="db",
    )
    srv.add_argument("--db-path", default=str(DEFAULT_DB_PATH))
    srv.add_argument("--redis-url", default=DEFAULT_REDIS_URL)
    srv.add_argument("--host", default="127.0.0.1")
    srv.add_argument("--port", type=int, default=8000)
    srv.set_defaults(func=cmd_serve)

    warm = sub.add_parser("stream-warm", help="Warm stream Redis state from train period")
    warm.add_argument("-i", "--input", default=str(DEFAULT_PREPARED))
    warm.add_argument("--redis-url", default=DEFAULT_REDIS_URL)
    warm.add_argument("--train-frac", type=float, default=0.7)
    warm.add_argument("--reset", action="store_true", help="Flush stream Redis DB first")
    warm.set_defaults(func=cmd_stream_warm)

    consumer = sub.add_parser(
        "stream-consumer",
        help="Run Kafka consumer → streaming features in Redis",
    )
    consumer.add_argument("--redis-url", default=DEFAULT_REDIS_URL)
    consumer.add_argument("--topic", default="fraud.transactions")
    _add_kafka_args(consumer)
    consumer.set_defaults(func=cmd_stream_consumer)

    dl = sub.add_parser("download", help="Download IEEE-CIS from Kaggle")
    dl.add_argument("-o", "--output", default=str(DEFAULT_RAW_DIR))
    dl.set_defaults(func=cmd_download)

    prep = sub.add_parser("prepare", help="Prepare IEEE-CIS data for training/replay")
    prep.add_argument("-i", "--input", default=str(DEFAULT_RAW_DIR))
    prep.add_argument("-o", "--output", default=str(DEFAULT_PREPARED))
    prep.add_argument("--sample", type=int, default=None, help="Use N rows for faster dev")
    prep.add_argument("--train-frac", type=float, default=0.7)
    prep.set_defaults(func=cmd_prepare)

    train = sub.add_parser("train", help="Train a fraud classifier")
    train.add_argument("-i", "--input", default=str(DEFAULT_PREPARED))
    train.add_argument("-o", "--output", default="models/fraud_model.joblib")
    train.add_argument("--model", choices=["logistic", "random_forest"], default="logistic")
    train.add_argument("--train-frac", type=float, default=0.7)
    _add_threshold_args(train)
    train.set_defaults(func=cmd_train)

    rpl = sub.add_parser("replay", help="Score IEEE holdout data as fake real-time stream")
    rpl.add_argument("-i", "--input", default=str(DEFAULT_PREPARED))
    rpl.add_argument("-m", "--model", default="models/fraud_model.joblib")
    rpl.add_argument("--train-frac", type=float, default=0.7)
    rpl.add_argument(
        "--target",
        choices=["batch", "api", "stream", "kafka"],
        default="batch",
        help="batch, api=HTTP, stream=direct Redis, kafka=hybrid API via event bus",
    )
    rpl.add_argument(
        "--feature-source",
        choices=["db", "redis", "feast", "hybrid"],
        default="db",
        help="API feature source (api target only; kafka always uses hybrid)",
    )
    rpl.add_argument("--db-path", default=str(DEFAULT_DB_PATH))
    rpl.add_argument("--redis-url", default=DEFAULT_REDIS_URL)
    rpl.add_argument("--api-port", type=int, default=8000)
    rpl.add_argument("--rate", type=float, default=0.0, help="Txns/sec (0=batch)")
    rpl.add_argument("--limit", type=int, default=None, help="Max rows to replay")
    rpl.add_argument("--log-every", type=int, default=500)
    rpl.add_argument("--measure-latency", action="store_true",
                     help="Score row-by-row to capture latency (slower)")
    _add_kafka_args(rpl)
    _add_cost_args(rpl)
    rpl.set_defaults(func=cmd_replay)

    it = sub.add_parser(
        "iterate",
        help="Train + replay + record iteration metrics (model, business, distribution)",
    )
    it.add_argument("--name", required=True, help="Iteration name, e.g. baseline")
    it.add_argument("--description", default="", help="What changed in this iteration")
    it.add_argument("--notes", default="", help="Freeform notes")
    it.add_argument("-i", "--input", default=str(DEFAULT_PREPARED))
    it.add_argument("-o", "--output", default="models/fraud_model.joblib")
    it.add_argument("--model", choices=["logistic", "random_forest"], default="logistic")
    it.add_argument("--train-frac", type=float, default=0.7)
    it.add_argument(
        "--target",
        choices=["batch", "api", "stream", "kafka"],
        default="batch",
    )
    it.add_argument(
        "--feature-source",
        choices=["db", "redis", "feast", "hybrid"],
        default="db",
    )
    it.add_argument("--db-path", default=str(DEFAULT_DB_PATH))
    it.add_argument("--redis-url", default=DEFAULT_REDIS_URL)
    it.add_argument("--api-port", type=int, default=8000)
    it.add_argument("--limit", type=int, default=None, help="Cap replay rows for dev")
    it.add_argument("--rate", type=float, default=0.0, help="Txns/sec (0=max, stream/batch)")
    it.add_argument("--log-every", type=int, default=5000)
    it.add_argument("--runs-dir", default="runs")
    it.add_argument("--measure-latency", action="store_true")
    _add_kafka_args(it)
    _add_threshold_args(it)
    _add_cost_args(it)
    it.set_defaults(func=cmd_iterate)

    runs = sub.add_parser("runs", help="List, inspect, or compare recorded iterations")
    runs_sub = runs.add_subparsers(dest="runs_command", required=True)

    runs_list = runs_sub.add_parser("list", help="List recorded iterations")
    runs_list.add_argument("--runs-dir", default="runs")
    runs_list.set_defaults(func=cmd_runs_list)

    runs_show = runs_sub.add_parser("show", help="Show one iteration manifest")
    runs_show.add_argument("run_id", help="e.g. iter-001")
    runs_show.add_argument("--runs-dir", default="runs")
    runs_show.add_argument("--json", action="store_true")
    runs_show.set_defaults(func=cmd_runs_show)

    runs_cmp = runs_sub.add_parser("compare", help="Compare iterations side by side")
    runs_cmp.add_argument("run_ids", nargs="+", help="e.g. iter-001 iter-002")
    runs_cmp.add_argument("--runs-dir", default="runs")
    runs_cmp.add_argument("--json", action="store_true")
    runs_cmp.set_defaults(func=cmd_runs_compare)

    score = sub.add_parser("score", help="Score a sample transaction")
    score.add_argument("-i", "--input", default=str(DEFAULT_PREPARED))
    score.add_argument("-m", "--model", default="models/fraud_model.joblib")
    score.add_argument("--seed", type=int, default=7)
    score.set_defaults(func=cmd_score)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
