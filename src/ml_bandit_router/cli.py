"""CLI for ml-bandit-router."""

from __future__ import annotations

import argparse
import json
import random

from . import __version__
from .core import BanditRouter, run_episode


def build_parser():
    p = argparse.ArgumentParser(
        prog="ml-bandit-router", description="Compare bandit policies on Bernoulli arms."
    )
    p.add_argument("--policy", choices=["epsilon_greedy", "ucb1", "thompson"], default="ucb1")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--json", action="store_true")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    rates = {"arm-a": 0.2, "arm-b": 0.5, "arm-c": 0.8}
    rng = random.Random(args.seed)
    router = BanditRouter(list(rates), policy=args.policy, seed=args.seed)
    result = run_episode(
        router, lambda arm: 1.0 if rng.random() < rates[arm] else 0.0, steps=args.steps
    )
    print(
        json.dumps(result, indent=2)
        if args.json
        else f"reward={result['total_reward']} arms={result['arms']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
