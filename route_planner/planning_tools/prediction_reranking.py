"""Prediction-dictionary adapter for the trainable memory ranker."""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping


def rerank_precursor_predictions(
    ranker: Any,
    target: str,
    prediction: Mapping[str, Any],
    requested_top_k: int,
) -> Dict[str, Any]:
    output = dict(prediction)
    reactants = list(output.get("reactants") or ())
    scores = list(output.get("scores") or ())
    templates = list(output.get("templates", output.get("template")) or ())
    if not reactants or not scores:
        return output

    usable = min(len(reactants), len(scores), int(requested_top_k))
    reactants = reactants[:usable]
    scores = scores[:usable]
    result = ranker.rerank(target, reactants, scores, templates)
    order = list(result["order"])
    output["reactants"] = [reactants[index] for index in order]
    output["scores"] = list(result["scores"])
    output["template"] = [
        templates[index] if index < len(templates) else None for index in order
    ]
    for field, default in (
        ("sources", "MODEL"),
        ("source_ranks", None),
        ("source_top_ks", requested_top_k),
        ("database_reaction_ids", ()),
        ("candidate_metadata", {}),
    ):
        original = list(output.get(field) or ())
        output[field] = [
            original[index] if index < len(original) else default for index in order
        ]
    output.pop("templates", None)
    output["costs"] = [
        -math.log(max(1.0e-12, float(score))) for score in output["scores"]
    ]
    output["trained_memory_scores"] = list(result["learned_scores"])
    return output


__all__ = ["rerank_precursor_predictions"]
