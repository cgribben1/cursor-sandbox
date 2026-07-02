from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

REVIEW_THRESHOLD = 0.3
BLOCK_THRESHOLD = 0.7


@dataclass
class CostConfig:
    """Configurable business costs for fraud operations."""

    review_cost_usd: float = 5.0
    block_legit_cost_usd: float = 50.0
    analyst_minutes_per_review: float = 3.0
    fraud_loss_multiplier: float = 1.0  # FN cost = amount × multiplier
    fraud_saved_multiplier: float = 1.0  # TP benefit = amount × multiplier


@dataclass
class ThresholdConfig:
    review_threshold: float = REVIEW_THRESHOLD
    block_threshold: float = BLOCK_THRESHOLD


def actions_from_probs(
    probs: np.ndarray,
    thresholds: ThresholdConfig | None = None,
) -> np.ndarray:
    thresholds = thresholds or ThresholdConfig()
    review = thresholds.review_threshold
    block = thresholds.block_threshold
    actions = []
    for p in probs:
        if p >= block:
            actions.append("block")
        elif p >= review:
            actions.append("review")
        else:
            actions.append("allow")
    return np.array(actions)


def flagged_from_probs(
    probs: np.ndarray,
    review_threshold: float = REVIEW_THRESHOLD,
) -> np.ndarray:
    return (probs >= review_threshold).astype(int)


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def compute_model_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    *,
    label: str = "holdout",
    review_threshold: float = REVIEW_THRESHOLD,
) -> dict:
    y_pred = flagged_from_probs(probs, review_threshold)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    counts = confusion_counts(y_true, y_pred)
    metrics: dict = {
        "split": label,
        "n": int(len(y_true)),
        "fraud_rate": round(float(y_true.mean()), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "review_threshold": review_threshold,
        "confusion": counts,
    }
    if len(np.unique(y_true)) > 1:
        metrics["roc_auc"] = round(float(roc_auc_score(y_true, probs)), 4)
        metrics["pr_auc"] = round(float(average_precision_score(y_true, probs)), 4)
    else:
        metrics["roc_auc"] = None
        metrics["pr_auc"] = None
    return metrics


def compute_prediction_distribution(
    probs: np.ndarray,
    y_true: np.ndarray,
    actions: np.ndarray,
) -> dict:
    bins = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    hist, _ = np.histogram(probs, bins=bins)
    fraud_mask = y_true == 1
    legit_mask = ~fraud_mask

    action_counts: dict[str, int] = {"allow": 0, "review": 0, "block": 0}
    for action in actions:
        action_counts[str(action)] += 1

    percentiles = np.percentile(probs, [10, 25, 50, 75, 90, 95, 99])
    return {
        "n": int(len(probs)),
        "prob_histogram": {
            "bins": bins,
            "counts": [int(x) for x in hist],
        },
        "prob_percentiles": {
            "p10": round(float(percentiles[0]), 4),
            "p25": round(float(percentiles[1]), 4),
            "p50": round(float(percentiles[2]), 4),
            "p75": round(float(percentiles[3]), 4),
            "p90": round(float(percentiles[4]), 4),
            "p95": round(float(percentiles[5]), 4),
            "p99": round(float(percentiles[6]), 4),
        },
        "mean_prob": round(float(probs.mean()), 4),
        "mean_prob_fraud": round(float(probs[fraud_mask].mean()), 4) if fraud_mask.any() else None,
        "mean_prob_legit": round(float(probs[legit_mask].mean()), 4) if legit_mask.any() else None,
        "score_separation": round(
            float(probs[fraud_mask].mean() - probs[legit_mask].mean()), 4
        )
        if fraud_mask.any() and legit_mask.any()
        else None,
        "actions": action_counts,
        "action_rates": {
            k: round(v / len(probs), 4) for k, v in action_counts.items()
        },
        "flagged_rate": round(float((probs >= REVIEW_THRESHOLD).mean()), 4),
    }


def compute_business_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    amounts: np.ndarray,
    actions: np.ndarray,
    costs: CostConfig | None = None,
) -> dict:
    costs = costs or CostConfig()
    flagged = probs >= REVIEW_THRESHOLD

    tp = flagged & (y_true == 1)
    fp = flagged & (y_true == 0)
    fn = (~flagged) & (y_true == 1)
    tn = (~flagged) & (y_true == 0)

    blocked_legit = (actions == "block") & (y_true == 0)
    reviewed_legit = (actions == "review") & (y_true == 0)
    reviewed_fraud = (actions == "review") & (y_true == 1)
    blocked_fraud = (actions == "block") & (y_true == 1)

    fraud_prevented_usd = float(amounts[tp].sum() * costs.fraud_saved_multiplier)
    fraud_missed_usd = float(amounts[fn].sum() * costs.fraud_loss_multiplier)
    false_review_cost_usd = float(
        (reviewed_legit.sum() + reviewed_fraud.sum()) * costs.review_cost_usd
    )
    false_block_cost_usd = float(blocked_legit.sum() * costs.block_legit_cost_usd)
    total_review_count = int((actions == "review").sum())
    analyst_hours = round(
        total_review_count * costs.analyst_minutes_per_review / 60.0, 2
    )

    gross_loss_usd = fraud_missed_usd + false_review_cost_usd + false_block_cost_usd
    net_value_usd = fraud_prevented_usd - gross_loss_usd

    return {
        "cost_config": asdict(costs),
        "fraud_prevented_usd": round(fraud_prevented_usd, 2),
        "fraud_missed_usd": round(fraud_missed_usd, 2),
        "false_review_cost_usd": round(false_review_cost_usd, 2),
        "false_block_cost_usd": round(false_block_cost_usd, 2),
        "gross_loss_usd": round(gross_loss_usd, 2),
        "net_value_usd": round(net_value_usd, 2),
        "review_queue_size": total_review_count,
        "analyst_hours": analyst_hours,
        "counts": {
            "true_positives": int(tp.sum()),
            "false_positives": int(fp.sum()),
            "false_negatives": int(fn.sum()),
            "true_negatives": int(tn.sum()),
            "blocked_legit": int(blocked_legit.sum()),
            "reviewed_legit": int(reviewed_legit.sum()),
            "blocked_fraud": int(blocked_fraud.sum()),
            "reviewed_fraud": int(reviewed_fraud.sum()),
        },
    }


def compute_system_metrics(
    *,
    n_scored: int,
    wall_clock_seconds: float,
    latency_ms: list[float] | None = None,
    error_count: int = 0,
    mode: str = "batch_replay",
) -> dict:
    throughput_tps = round(n_scored / wall_clock_seconds, 2) if wall_clock_seconds > 0 else None
    result: dict = {
        "mode": mode,
        "n_scored": n_scored,
        "wall_clock_seconds": round(wall_clock_seconds, 3),
        "throughput_tps": throughput_tps,
        "error_count": error_count,
        "error_rate": round(error_count / n_scored, 6) if n_scored else 0.0,
        "latency_ms": None,
    }
    if latency_ms:
        arr = np.array(latency_ms)
        result["latency_ms"] = {
            "p50": round(float(np.percentile(arr, 50)), 3),
            "p95": round(float(np.percentile(arr, 95)), 3),
            "p99": round(float(np.percentile(arr, 99)), 3),
            "mean": round(float(arr.mean()), 3),
        }
    return result


def build_evaluation_bundle(
    y_true: np.ndarray,
    probs: np.ndarray,
    amounts: np.ndarray,
    *,
    label: str = "holdout",
    costs: CostConfig | None = None,
    thresholds: ThresholdConfig | None = None,
    wall_clock_seconds: float | None = None,
    latency_ms: list[float] | None = None,
    mode: str = "batch_replay",
) -> dict:
    thresholds = thresholds or ThresholdConfig()
    actions = actions_from_probs(probs, thresholds)
    bundle = {
        "model": compute_model_metrics(
            y_true,
            probs,
            label=label,
            review_threshold=thresholds.review_threshold,
        ),
        "prediction_distribution": compute_prediction_distribution(probs, y_true, actions),
        "business": compute_business_metrics(y_true, probs, amounts, actions, costs),
    }
    if wall_clock_seconds is not None:
        bundle["system"] = compute_system_metrics(
            n_scored=len(y_true),
            wall_clock_seconds=wall_clock_seconds,
            latency_ms=latency_ms,
            mode=mode,
        )
    return bundle
