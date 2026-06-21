#!/usr/bin/env python3
"""Estimate pi with a simple Monte Carlo simulation."""

from __future__ import annotations

import argparse
import math
import random
from time import perf_counter


def estimate_pi(samples: int, seed: int | None = None) -> tuple[float, int]:
    """Return a pi estimate and number of points inside the unit circle."""
    rng = random.Random(seed)
    inside = 0

    for _ in range(samples):
        x = rng.random()
        y = rng.random()
        if x * x + y * y <= 1.0:
            inside += 1

    return 4.0 * inside / samples, inside


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Estimate pi by sampling random points in a unit square."
    )
    parser.add_argument(
        "-n",
        "--samples",
        type=int,
        default=100_000,
        help="number of random points to sample (default: 100000)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="optional random seed for reproducible runs",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.samples <= 0:
        raise SystemExit("samples must be a positive integer")

    started = perf_counter()
    pi_estimate, inside = estimate_pi(args.samples, args.seed)
    elapsed = perf_counter() - started
    error = abs(pi_estimate - math.pi)

    print(f"samples: {args.samples:,}")
    print(f"inside circle: {inside:,}")
    print(f"pi estimate: {pi_estimate:.8f}")
    print(f"actual pi: {math.pi:.8f}")
    print(f"absolute error: {error:.8f}")
    print(f"elapsed: {elapsed:.3f}s")


if __name__ == "__main__":
    main()
