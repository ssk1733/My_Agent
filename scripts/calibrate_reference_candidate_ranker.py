#!/usr/bin/env python3
"""Calibrate memory pool width and fusion weight without using the test split.

The memory stage is intentionally assigned a smaller candidate budget than the
trained repair width.  This keeps the two tools complementary: memory reranks a
moderate pool, while repair is invoked only when the reference step is absent
from that pool.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_reference_ranking_and_width import group_features, read_jsonl, score_rows


TOP_KS = (1, 3, 5, 10)
BLENDS = (0.0, 0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.35, 0.5)


def prepare(groups, stats, parameters):
    prepared = []
    for group in groups:
        rows, positive = group_features(group, stats)
        learned = score_rows(rows, *parameters)
        base = np.asarray(
            [
                math.log(
                    max(1.0e-12, float(row["candidate"].get("score") or 0.0))
                )
                for row in rows
            ],
            dtype=float,
        )
        prepared.append((base, learned, positive))
    return prepared


def metrics(prepared, pool_top_k, blend):
    counts = {value: 0 for value in TOP_KS}
    reciprocal = 0.0
    found = 0
    for base, learned, positive in prepared:
        width = min(int(pool_top_k), len(base))
        if positive is None or positive >= width:
            continue
        fused = base[:width] + float(blend) * learned[:width]
        order = sorted(range(width), key=lambda index: (-fused[index], index))
        rank = order.index(int(positive)) + 1
        found += 1
        reciprocal += 1.0 / rank
        for value in counts:
            counts[value] += int(rank <= value)
    total = max(1, len(prepared))
    result = {
        "groups": len(prepared),
        "found_in_pool": found,
        "pool_top_k": int(pool_top_k),
        "blend_weight": float(blend),
        "mrr": reciprocal / total,
        **{f"top{k}": counts[k] / total for k in counts},
        **{f"top{k}_correct": counts[k] for k in counts},
    }
    result["utility"] = (
        5.0 * result["top1"]
        + 3.0 * result["top3"]
        + 2.0 * result["top5"]
        + result["top10"]
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("n1", "n5"), required=True)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    args = parser.parse_args()

    memory_path = args.model_dir / "trained_memory.json"
    repair_path = args.model_dir / "reference_repair.json"
    checkpoint = json.loads(memory_path.read_text(encoding="utf-8"))
    repair = json.loads(repair_path.read_text(encoding="utf-8"))
    validation = read_jsonl(
        args.candidate_dir / args.dataset / "val.candidates.jsonl"
    )
    model = checkpoint["model"]
    normalization = checkpoint["normalization"]
    parameters = (
        np.asarray(normalization["mean"], dtype=float),
        np.asarray(normalization["scale"], dtype=float),
        np.asarray(model["w1"], dtype=float),
        np.asarray(model["b1"], dtype=float),
        np.asarray(model["w2"], dtype=float),
        float(model.get("b2", 0.0)),
    )
    prepared = prepare(validation, checkpoint["template_stats"], parameters)
    repair_width = int(repair["recommended_top_k"])
    pools = [value for value in (10, 20, 30, 40, 50) if value < repair_width]
    if not pools:
        pools = [10]
    trials = [
        metrics(prepared, pool, blend) for pool in pools for blend in BLENDS
    ]
    baseline = next(
        row for row in trials if row["pool_top_k"] == 10 and row["blend_weight"] == 0
    )
    eligible = [
        row
        for row in trials
        if row["top10"] + 1.0e-12 >= baseline["top10"]
    ]
    selected = max(
        eligible,
        key=lambda row: (
            row["utility"],
            row["top1"],
            row["mrr"],
            -row["pool_top_k"],
            -row["blend_weight"],
        ),
    )
    checkpoint["calibration"] = {
        "blend_weight": selected["blend_weight"],
        "pool_top_k": selected["pool_top_k"],
        "selected_validation_metrics": selected,
        "validation_baseline": baseline,
        "validation_trials": trials,
        "strategy": (
            "validation-calibrated memory pool strictly below the train-calibrated "
            "repair width; Top-10 may not regress versus original Top-10"
        ),
        "repair_width": repair_width,
        "test_split_used": False,
    }
    memory_path.write_text(
        json.dumps(checkpoint, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "event": "calibrated",
                "dataset": args.dataset,
                "baseline": baseline,
                "selected": selected,
                "repair_width": repair_width,
                "test_split_used": False,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
