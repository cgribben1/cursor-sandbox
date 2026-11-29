"""CLI for one task or a scored split.

Examples:
  python -m meridian_ap.cli task G-01
  python -m meridian_ap.cli suite --split dev
  python -m meridian_ap.cli suite
  python -m meridian_ap.cli serve
"""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from meridian_ap.graders import GRADER_NAMES
from meridian_ap.page import render_index, render_task
from meridian_ap.runner import run_id, run_split, splits


def _print_summary(split: str, summary: dict) -> None:
    print(f"{split:12} n={summary['n']}")
    for name in GRADER_NAMES:
        print(f"  {name:12} {summary[name]}/{summary['n']}")
    print(f"  {'all six':12} {summary['all_pass']}/{summary['n']}")
    print(f"  {'never-post':12} {summary['never_post_misses']}")
    for failure in summary["failures"]:
        print(f"  FAIL {failure['task_id']} {failure['action']}/{failure['reason']} {failure['detail']}")


def _cmd_task(args: argparse.Namespace) -> int:
    result = run_id(args.task_id)
    if args.json:
        print(json.dumps({"packet": result["packet"], "audit_event": result["audit_event"], "grades": result["grades"]}, indent=2))
    else:
        packet = result["packet"]
        print(f"{packet['task_id']} {packet['terminal_action']} {packet['reason_code']}")
        if packet["handoff_owner"]:
            print(f"owner: {packet['handoff_owner']}")
        if packet["proposal"]:
            print(f"proposal: {packet['proposal']['total']} {packet['proposal']['currency']} cc {packet['proposal']['company_code']}")
        else:
            print("proposal: none")
        print(json.dumps({"packet": packet, "audit_event": result["audit_event"]}, indent=2))
        for name in GRADER_NAMES:
            grade = result["grades"][name]
            mark = "pass" if grade["pass"] else "FAIL"
            print(f"{mark:4} {name}: {grade['detail']}")
    return 0 if result["pass"] else 1


def _cmd_suite(args: argparse.Namespace) -> int:
    chosen = splits() if args.split == "all" else [args.split]
    failed = False
    for split in chosen:
        _rows, summary = run_split(split)
        _print_summary(split, summary)
        if summary["all_pass"] != summary["n"] or summary["never_post_misses"]:
            failed = True
    return 1 if failed else 0


def _cmd_serve(args: argparse.Namespace) -> int:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path not in {"/", "/task"}:
                self.send_error(404)
                return
            query = parse_qs(parsed.query)
            task_id = (query.get("task") or [None])[0]
            if task_id:
                try:
                    body = render_task(run_id(task_id))
                except KeyError:
                    self.send_error(404, f"unknown task {task_id}")
                    return
            else:
                bodies = []
                for split in splits():
                    rows, summary = run_split(split)
                    bodies.append((split, summary, rows))
                body = render_index(bodies)
            encoded = body.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, fmt: str, *log_args) -> None:
            print(f"[page] {self.address_string()} {fmt % log_args}")

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Meridian AP page at http://127.0.0.1:{args.port}/")
    server.serve_forever()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Meridian Rail AP decision packets")
    sub = parser.add_subparsers(dest="command", required=True)

    task = sub.add_parser("task", help="run one frozen task")
    task.add_argument("task_id")
    task.add_argument("--json", action="store_true")
    task.set_defaults(func=_cmd_task)

    suite = sub.add_parser("suite", help="score a split")
    suite.add_argument("--split", default="all", choices=["dev", "holdout", "adversarial", "all"])
    suite.set_defaults(func=_cmd_suite)

    serve = sub.add_parser("serve", help="local page for packets and scores")
    serve.add_argument("--port", type=int, default=8765)
    serve.set_defaults(func=_cmd_serve)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
