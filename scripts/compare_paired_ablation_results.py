#!/usr/bin/env python3
"""Paired bootstrap and McNemar comparison for two ablation JSONL files."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any


def load(path: Path) -> dict[str, bool]:
    rows: dict[str, bool] = {}
    with path.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if not line.strip():
                continue
            item = json.loads(line)
            key = str(item.get("benchmark_id", item.get("target", item.get("index", index))))
            if "route_top_k_hits" in item:
                value = bool((item.get("route_top_k_hits") or {}).get("10"))
            elif "topk" in item:
                value = bool((item.get("topk") or {}).get("10"))
            else:
                value = bool(item.get("solved", False))
            rows[key] = value
    return rows


def exact_mcnemar(discordant_left_only: int, discordant_right_only: int) -> float:
    n = discordant_left_only + discordant_right_only
    if n == 0:
        return 1.0
    smaller = min(discordant_left_only, discordant_right_only)
    tail = sum(math.comb(n, k) for k in range(smaller + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--left", type=Path, required=True)
    parser.add_argument("--right", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261217)
    args = parser.parse_args()
    left = load(args.left)
    right = load(args.right)
    keys = sorted(set(left) & set(right))
    if not keys:
        raise SystemExit("No common target IDs between the two JSONL files")
    pairs = [(left[key], right[key]) for key in keys]
    left_only = sum(a and not b for a, b in pairs)
    right_only = sum(b and not a for a, b in pairs)
    left_rate = sum(a for a, _ in pairs) / len(pairs)
    right_rate = sum(b for _, b in pairs) / len(pairs)
    deltas: list[float] = []
    rng = random.Random(args.seed)
    for _ in range(max(1, args.bootstrap)):
        sample = [pairs[rng.randrange(len(pairs))] for _ in pairs]
        deltas.append(sum(int(b) - int(a) for a, b in sample) / len(sample))
    deltas.sort()
    lo = deltas[int(0.025 * (len(deltas) - 1))]
    hi = deltas[int(0.975 * (len(deltas) - 1))]
    result: dict[str, Any] = {
        "n_common": len(keys),
        "left_success": sum(a for a, _ in pairs),
        "right_success": sum(b for _, b in pairs),
        "left_rate": left_rate,
        "right_rate": right_rate,
        "delta_right_minus_left": right_rate - left_rate,
        "bootstrap_95ci": [lo, hi],
        "mcnemar_left_only": left_only,
        "mcnemar_right_only": right_only,
        "mcnemar_exact_p": exact_mcnemar(left_only, right_only),
        "bootstrap_seed": args.seed,
        "bootstrap_samples": len(deltas),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
