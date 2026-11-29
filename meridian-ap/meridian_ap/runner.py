"""Run one task or a split and grade the packet."""

from __future__ import annotations

from meridian_ap.fixtures import Task, by_id, by_split, catalog
from meridian_ap.graders import GRADER_NAMES, grade_all
from meridian_ap.policy import decide


def run_task(task: Task) -> dict:
    packet, audit = decide(task.case)
    graded = grade_all(task.case, task.label, packet, audit)
    return {
        "task_id": task.task_id,
        "split": task.split,
        "packet": packet,
        "audit_event": audit,
        "grades": graded["grades"],
        "pass": graded["pass"],
        "never_post_miss": graded["never_post_miss"],
        "rendered_email": task.rendered_email,
        "rendered_invoice": task.rendered_invoice,
    }


def run_id(task_id: str) -> dict:
    return run_task(by_id(task_id))


def summarise(rows: list[dict]) -> dict:
    summary = {"n": len(rows), "all_pass": sum(1 for row in rows if row["pass"])}
    for name in GRADER_NAMES:
        summary[name] = sum(1 for row in rows if row["grades"][name]["pass"])
    summary["never_post_misses"] = sum(1 for row in rows if row["never_post_miss"])
    summary["failures"] = [
        {
            "task_id": row["task_id"],
            "reason": row["packet"]["reason_code"],
            "action": row["packet"]["terminal_action"],
            "failed": [name for name in GRADER_NAMES if not row["grades"][name]["pass"]],
            "detail": {name: row["grades"][name]["detail"] for name in GRADER_NAMES if not row["grades"][name]["pass"]},
        }
        for row in rows
        if not row["pass"] or row["never_post_miss"]
    ]
    return summary


def run_split(split: str) -> tuple[list[dict], dict]:
    tasks = by_split(split)
    rows = [run_task(task) for task in tasks]
    return rows, summarise(rows)


def splits() -> list[str]:
    found = []
    for name in ("dev", "holdout", "adversarial"):
        if any(task.split == name for task in catalog()):
            found.append(name)
    return found
