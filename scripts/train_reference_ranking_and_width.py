#!/usr/bin/env python3
"""Train candidate memory and repair width from reference-step hard candidates."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from route_planner.planning_tools.reference_width_policy import SCHEMA_VERSION as REPAIR_SCHEMA
from route_planner.planning_tools.learned_candidate_ranking import (
    FEATURE_NAMES,
    SCHEMA_VERSION,
    candidate_features,
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def template_statistics(groups: Sequence[Mapping[str, Any]]) -> dict[str, list[int]]:
    stats: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for group in groups:
        gold = group.get("gold_canonical")
        for candidate in group.get("candidates") or ():
            key = str(candidate.get("template") or "")
            stats[key][1] += 1
            stats[key][0] += int(candidate.get("canonical") == gold)
    return dict(stats)


def group_features(group: Mapping[str, Any], stats: Mapping[str, Sequence[float]]):
    rows = []
    positive = None
    for index, candidate in enumerate(group.get("candidates") or ()):
        try:
            features = candidate_features(
                str(group["product"]),
                str(candidate["reactants"]),
                candidate.get("template"),
                stats,
            )
        except Exception:
            continue
        row = {"candidate": candidate, "features": features}
        if candidate.get("canonical") == group.get("gold_canonical") and positive is None:
            positive = len(rows)
        rows.append(row)
    return rows, positive


def build_training_rows(groups, stats, negatives_per_group: int):
    features = []
    pairs = []
    used_groups = 0
    for group in groups:
        rows, positive = group_features(group, stats)
        if positive is None:
            continue
        positive_index = len(features)
        features.append(rows[positive]["features"])
        negatives = [row for index, row in enumerate(rows) if index != positive]
        negatives = negatives[:negatives_per_group]
        for negative in negatives:
            negative_index = len(features)
            features.append(negative["features"])
            pairs.append((positive_index, negative_index))
        used_groups += 1
    return np.asarray(features, dtype=float), np.asarray(pairs, dtype=int), used_groups


def fit_pairwise_mlp(x, pairs, *, hidden_size, epochs, learning_rate, seed):
    mean = np.mean(x, axis=0)
    scale = np.std(x, axis=0)
    scale[scale < 1.0e-8] = 1.0
    z = (x - mean) / scale
    winners, losers = pairs[:, 0], pairs[:, 1]
    rng = np.random.RandomState(seed)
    w1 = rng.normal(0.0, 0.08, size=(z.shape[1], hidden_size))
    b1 = np.zeros(hidden_size, dtype=float)
    w2 = rng.normal(0.0, 0.08, size=hidden_size)
    b2 = 0.0
    loss = math.inf
    for _ in range(epochs):
        hidden = np.tanh(z @ w1 + b1)
        scores = hidden @ w2 + b2
        differences = np.clip(scores[winners] - scores[losers], -40.0, 40.0)
        loss = float(np.mean(np.logaddexp(0.0, -differences)))
        pair_gradient = -1.0 / (1.0 + np.exp(differences)) / len(pairs)
        gradient = np.zeros(len(x), dtype=float)
        np.add.at(gradient, winners, pair_gradient)
        np.add.at(gradient, losers, -pair_gradient)
        grad_w2 = hidden.T @ gradient
        grad_b2 = float(np.sum(gradient))
        grad_hidden = np.outer(gradient, w2)
        grad_pre = grad_hidden * (1.0 - hidden * hidden)
        w1 -= learning_rate * (z.T @ grad_pre)
        b1 -= learning_rate * np.sum(grad_pre, axis=0)
        w2 -= learning_rate * grad_w2
        b2 -= learning_rate * grad_b2
    return mean, scale, w1, b1, w2, b2, loss


def score_rows(rows, mean, scale, w1, b1, w2, b2):
    if not rows:
        return np.asarray([], dtype=float)
    x = np.asarray([row["features"] for row in rows], dtype=float)
    hidden = np.tanh(((x - mean) / scale) @ w1 + b1)
    return hidden @ w2 + b2


def metrics(groups, stats, parameters, blend):
    mean, scale, w1, b1, w2, b2 = parameters
    counts = {1: 0, 3: 0, 5: 0, 10: 0}
    found = evaluated = 0
    reciprocal = 0.0
    for group in groups:
        rows, positive = group_features(group, stats)
        if positive is None or not rows:
            evaluated += 1
            continue
        learned = score_rows(rows, mean, scale, w1, b1, w2, b2)
        base = np.asarray([
            math.log(max(1.0e-12, float(row["candidate"].get("score") or 0.0)))
            for row in rows
        ])
        fused = base + blend * learned
        order = sorted(range(len(rows)), key=lambda index: (-fused[index], index))
        rank = order.index(positive) + 1
        found += 1
        evaluated += 1
        reciprocal += 1.0 / rank
        for k in counts:
            counts[k] += int(rank <= k)
    return {
        "groups": evaluated,
        "found_in_pool": found,
        "mrr": reciprocal / max(1, evaluated),
        **{f"top{k}": counts[k] / max(1, evaluated) for k in counts},
        **{f"top{k}_correct": counts[k] for k in counts},
    }


def choose_blend(groups, stats, parameters):
    trials = []
    for blend in (0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
        result = metrics(groups, stats, parameters, blend)

        utility = 5 * result["top1"] + 3 * result["top3"] + 2 * result["top5"] + result["top10"]
        trials.append({"blend_weight": blend, "utility": utility, **result})
    baseline = trials[0]
    eligible = [trial for trial in trials if trial["top10"] + 1.0e-12 >= baseline["top10"]]
    selected = max(eligible, key=lambda row: (row["utility"], row["top1"], -row["blend_weight"]))
    return selected, trials


def repair_checkpoint(train_groups, validation_groups, max_top_k):
    widths = [width for width in (20, 30, 40, 50, 75, 100) if width <= max_top_k]
    misses = [group for group in train_groups if not group.get("gold_rank") or int(group["gold_rank"]) > 10]
    recoverable = sum(group.get("gold_rank") is not None for group in misses)
    recovery = {
        width: sum(
            group.get("gold_rank") is not None and int(group["gold_rank"]) <= width
            for group in misses
        )
        for width in widths
    }
    maximum = max(recovery.values(), default=0)
    target = 0.98 * maximum
    recommended = next((width for width in widths if recovery[width] >= target), widths[-1])
    return {
        "schema_version": REPAIR_SCHEMA,
        "base_top_k": 10,
        "recommended_top_k": recommended,
        "max_top_k": max_top_k,
        "training": {
            "objective": "smallest width retaining at least 98% of recoverable train misses",
            "train_groups": len(train_groups),
            "initial_top10_misses": len(misses),
            "recoverable_within_pool": recoverable,
            "recovery_by_width": {str(key): value for key, value in recovery.items()},
            "validation_groups": len(validation_groups),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("n1", "n5"), required=True)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--hidden-size", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--learning-rate", type=float, default=0.02)
    parser.add_argument("--negatives-per-group", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-top-k", type=int, default=50)
    args = parser.parse_args()

    train_groups = read_jsonl(args.candidate_dir / args.dataset / "train.candidates.jsonl")
    validation_groups = read_jsonl(args.candidate_dir / args.dataset / "val.candidates.jsonl")
    stats = template_statistics(train_groups)
    x, pairs, used_groups = build_training_rows(train_groups, stats, args.negatives_per_group)
    if len(pairs) == 0:
        raise ValueError("no positive-vs-hard-negative pairs were collected")
    parameters = fit_pairwise_mlp(
        x,
        pairs,
        hidden_size=args.hidden_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )
    mean, scale, w1, b1, w2, b2, loss = parameters
    model_parameters = (mean, scale, w1, b1, w2, b2)
    selected, trials = choose_blend(validation_groups, stats, model_parameters)
    checkpoint = {
        "schema_version": SCHEMA_VERSION,
        "feature_names": list(FEATURE_NAMES),
        "template_stats": stats,
        "normalization": {"mean": mean.tolist(), "scale": scale.tolist()},
        "model": {
            "type": "pairwise_mlp",
            "activation": "tanh",
            "w1": w1.tolist(),
            "b1": b1.tolist(),
            "w2": w2.tolist(),
            "b2": b2,
        },
        "calibration": {
            "blend_weight": selected["blend_weight"],
            "pool_top_k": args.max_top_k,
            "selected_validation_metrics": selected,
            "validation_trials": trials,
        },
        "training": {
            "dataset": args.dataset,
            "train_groups": len(train_groups),
            "groups_with_gold_in_pool": used_groups,
            "feature_rows": len(x),
            "pairs": len(pairs),
            "pairwise_loss": loss,
            "epochs": args.epochs,
            "seed": args.seed,
            "test_split_used": False,
        },
    }
    repair = repair_checkpoint(train_groups, validation_groups, args.max_top_k)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    memory_path = args.output_dir / "trained_memory.json"
    repair_path = args.output_dir / "reference_repair.json"
    memory_path.write_text(json.dumps(checkpoint, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    repair_path.write_text(json.dumps(repair, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "event": "trained",
        "dataset": args.dataset,
        "memory_checkpoint": str(memory_path),
        "repair_checkpoint": str(repair_path),
        "training": checkpoint["training"],
        "validation": selected,
        "repair": repair["training"],
        "recommended_top_k": repair["recommended_top_k"],
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
