"""Measure local backend training and sampling latency without external services."""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))


def percentile(samples: list[float], fraction: float) -> float:
    ordered = sorted(samples)
    return ordered[min(len(ordered) - 1, round((len(ordered) - 1) * fraction))]


def summarize(samples: list[float]) -> dict[str, float]:
    return {
        "mean_ms": statistics.mean(samples) * 1000,
        "p50_ms": percentile(samples, 0.50) * 1000,
        "p95_ms": percentile(samples, 0.95) * 1000,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.warmup < 0 or args.steps < 1:
        parser.error("--warmup must be nonnegative and --steps must be positive")

    from backend.trainer import BabelTrainer

    trainer = BabelTrainer(seed=args.seed, log_enabled=False)
    try:
        for _ in range(args.warmup):
            trainer.train_step()
            trainer.sample_round()

        train_times: list[float] = []
        sample_times: list[float] = []
        for _ in range(args.steps):
            start = time.perf_counter()
            trainer.train_step()
            train_times.append(time.perf_counter() - start)
            start = time.perf_counter()
            trainer.sample_round()
            sample_times.append(time.perf_counter() - start)
    finally:
        trainer.close()

    result = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "seed": args.seed,
        "warmup_iterations": args.warmup,
        "measured_iterations": args.steps,
        "train_step": summarize(train_times),
        "sample_round": summarize(sample_times),
    }
    payload = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()
