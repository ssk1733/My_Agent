"""Offline JSONL loading and pairwise MLP fitting for repair actions."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

from .learned_repair_policy import FEATURE_NAMES, SCHEMA_VERSION


def _feature_row(value: Any) -> List[float]:
    if isinstance(value, Mapping):
        row = [value.get(name, 0.0) for name in FEATURE_NAMES]
    else:
        row = list(value or ())
    if len(row) != len(FEATURE_NAMES):
        raise ValueError(
            "feature row has %d values; expected %d"
            % (len(row), len(FEATURE_NAMES)))
    result = np.asarray(row, dtype=float)
    if not np.all(np.isfinite(result)):
        raise ValueError("feature row contains non-finite values")
    return result.tolist()


def load_experience(paths: Iterable[str]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for path in paths:
        with Path(path).expanduser().open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                    if item.get("valid", True) is False:
                        continue
                    item["features"] = _feature_row(item.get("features"))
                    item["decision_id"] = str(item["decision_id"])
                    item["success"] = bool(item.get("success", False))
                    item["extra_queries"] = int(item.get("extra_queries", 0))
                    item["model_calls"] = int(item.get("model_calls", 0))
                except Exception as exc:
                    raise ValueError(
                        "%s:%d: %s" % (path, line_number, exc)) from exc
                rows.append(item)
    return rows


def _preferred(left: Mapping[str, Any], right: Mapping[str, Any]) -> int:
    """Return 1 if left wins, -1 if right wins, and 0 for a tie."""
    if bool(left["success"]) != bool(right["success"]):
        return 1 if left["success"] else -1
    if not left["success"]:
        return 0
    for field in ("extra_queries", "model_calls"):
        if int(left[field]) != int(right[field]):
            return 1 if int(left[field]) < int(right[field]) else -1
    return 0


def make_pairs(rows: Sequence[Mapping[str, Any]]) -> List[Tuple[int, int]]:
    grouped: Dict[str, List[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        grouped[str(row["decision_id"])].append(index)
    pairs: List[Tuple[int, int]] = []
    for indices in grouped.values():
        for offset, left_index in enumerate(indices):
            for right_index in indices[offset + 1:]:
                preference = _preferred(rows[left_index], rows[right_index])
                if preference > 0:
                    pairs.append((left_index, right_index))
                elif preference < 0:
                    pairs.append((right_index, left_index))
    return pairs


def check_group_leakage(rows: Sequence[Mapping[str, Any]]) -> None:
    """Reject a canonical target assigned to multiple declared splits."""
    assignments: Dict[str, set] = defaultdict(set)
    for row in rows:
        target = row.get("target_key")
        split = row.get("split")
        if target is not None and split is not None:
            assignments[str(target)].add(str(split))
    overlap = {key: values for key, values in assignments.items() if len(values) > 1}
    if overlap:
        first = next(iter(overlap.items()))
        raise ValueError(
            "target split leakage detected for %s: %s" % first)


def fit_pairwise_mlp(
    rows: Sequence[Mapping[str, Any]],
    *,
    hidden_size: int = 16,
    epochs: int = 500,
    learning_rate: float = 0.02,
    auxiliary_weight: float = 0.10,
    seed: int = 100,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    if len(rows) < 2:
        raise ValueError("at least two valid action rows are required")
    check_group_leakage(rows)
    pairs = make_pairs(rows)
    if not pairs:
        raise ValueError(
            "no comparable action pairs: collect successful alternatives or "
            "cost-distinct successful actions from the same decision")
    x = np.asarray([_feature_row(row["features"]) for row in rows], dtype=float)
    y = np.asarray([float(bool(row["success"])) for row in rows], dtype=float)
    mean = np.mean(x, axis=0)
    scale = np.std(x, axis=0)
    scale[scale < 1.0e-8] = 1.0
    z = (x - mean) / scale
    winners = np.asarray([pair[0] for pair in pairs], dtype=int)
    losers = np.asarray([pair[1] for pair in pairs], dtype=int)

    rng = np.random.RandomState(int(seed))
    hidden_size = int(hidden_size)
    if hidden_size < 1:
        raise ValueError("hidden_size must be positive")
    w1 = rng.normal(0.0, 0.08, size=(z.shape[1], hidden_size))
    b1 = np.zeros(hidden_size, dtype=float)
    w2 = rng.normal(0.0, 0.08, size=hidden_size)
    b2 = 0.0
    pair_loss = math.inf
    auxiliary_loss = math.inf

    for _ in range(int(epochs)):
        hidden = np.tanh(z @ w1 + b1)
        scores = hidden @ w2 + b2
        differences = scores[winners] - scores[losers]
        clipped = np.clip(differences, -40.0, 40.0)
        pair_loss = float(np.mean(np.logaddexp(0.0, -clipped)))
        pair_gradient = -1.0 / (1.0 + np.exp(clipped)) / len(pairs)
        score_gradient = np.zeros(len(rows), dtype=float)
        np.add.at(score_gradient, winners, pair_gradient)
        np.add.at(score_gradient, losers, -pair_gradient)

        probabilities = 1.0 / (1.0 + np.exp(-np.clip(scores, -40.0, 40.0)))
        auxiliary_loss = float(np.mean(
            -(y * np.log(np.clip(probabilities, 1e-8, 1.0))
              + (1.0 - y) * np.log(np.clip(1.0 - probabilities, 1e-8, 1.0)))))
        score_gradient += (
            float(auxiliary_weight) * (probabilities - y) / len(rows))

        grad_w2 = hidden.T @ score_gradient
        grad_b2 = float(np.sum(score_gradient))
        grad_hidden = np.outer(score_gradient, w2)
        grad_pre = grad_hidden * (1.0 - hidden * hidden)
        grad_w1 = z.T @ grad_pre
        grad_b1 = np.sum(grad_pre, axis=0)
        w1 -= float(learning_rate) * grad_w1
        b1 -= float(learning_rate) * grad_b1
        w2 -= float(learning_rate) * grad_w2
        b2 -= float(learning_rate) * grad_b2

    checkpoint = {
        "schema_version": SCHEMA_VERSION,
        "feature_names": list(FEATURE_NAMES),
        "normalization": {"mean": mean.tolist(), "scale": scale.tolist()},
        "model": {
            "type": "mlp",
            "activation": "tanh",
            "w1": w1.tolist(),
            "b1": b1.tolist(),
            "w2": w2.tolist(),
            "b2": b2,
        },
        "training": {
            "rows": len(rows),
            "decision_points": len({str(row["decision_id"]) for row in rows}),
            "comparable_pairs": len(pairs),
            "epochs": int(epochs),
            "seed": int(seed),
        },
    }
    diagnostics = {
        **checkpoint["training"],
        "pairwise_loss": pair_loss,
        "auxiliary_loss": auxiliary_loss,
    }
    return checkpoint, diagnostics


__all__ = [
    "check_group_leakage",
    "fit_pairwise_mlp",
    "load_experience",
    "make_pairs",
]
