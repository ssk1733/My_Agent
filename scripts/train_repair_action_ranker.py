#!/usr/bin/env python
"""Fit a local repair ranker from action-replay JSONL rows."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from route_planner.planning_tools.repair_policy_training import (
    fit_pairwise_mlp,
    load_experience,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hidden-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--learning-rate", type=float, default=0.02)
    parser.add_argument("--auxiliary-weight", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=100)
    args = parser.parse_args()

    rows = load_experience([str(path) for path in args.input])
    checkpoint, diagnostics = fit_pairwise_mlp(
        rows,
        hidden_size=args.hidden_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        auxiliary_weight=args.auxiliary_weight,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(checkpoint, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "event": "repair_policy_trained",
        "checkpoint": str(args.output),
        **diagnostics,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
