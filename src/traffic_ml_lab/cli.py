from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Traffic ML Lab CLI")
    sub = parser.add_subparsers(dest="command")

    serve = sub.add_parser("serve", help="Start the simulation server + dashboard")
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--reload", action="store_true")

    sub.add_parser("train", help="Train the Isolation Forest model from collected events")

    gen = sub.add_parser("generate-data", help="Generate offline training data")
    gen.add_argument("--minutes", type=int, default=10)
    gen.add_argument("--output", default="data/training_events.db")

    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]

    if args.command == "serve":
        cmd = [
            sys.executable,
            "-m",
            "uvicorn",
            "traffic_ml_lab.server:app",
            "--host",
            args.host,
            "--port",
            str(args.port),
        ]
        if args.reload:
            cmd.append("--reload")
        subprocess.run(cmd, cwd=root)
    elif args.command == "train":
        script = root / "scripts" / "train.py"
        subprocess.run([sys.executable, str(script)], cwd=root)
    elif args.command == "generate-data":
        script = root / "scripts" / "generate_data.py"
        subprocess.run(
            [sys.executable, str(script), "--minutes", str(args.minutes), "--output", args.output],
            cwd=root,
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
