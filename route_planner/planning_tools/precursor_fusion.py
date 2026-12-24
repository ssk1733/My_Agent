"""Source-aware candidate fusion for local retrosynthesis predictors."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from route_planner.reaction_catalog.molecule_comparison import canonicalize_smiles


def precursor_signature(value: str) -> Tuple[str, ...]:
    components = []
    for item in str(value or "").split("."):
        if not item:
            continue
        components.append(canonicalize_smiles(item) or item)
    return tuple(sorted(components))


class PrecursorPredictionFusion:
    """Run multiple one-step models and fuse duplicate precursor sets.

    Noisy-OR combines weighted source scores. Reciprocal-rank fusion uses
    weighted source ranks when the sources use different score scales.
    """

    def __init__(
        self,
        models: Mapping[str, Any],
        *,
        weights: Optional[Mapping[str, float]] = None,
        candidate_beam_width: int = 50,
        consensus_bonus: float = 0.05,
        fusion_method: str = "noisy_or",
        top1_safe_enabled: bool = False,
        top1_anchor_model: Optional[str] = None,
        top1_tie_epsilon: float = 1.0e-6,
    ) -> None:
        self.models = dict(models)
        self.weights = {
            name: max(0.0, float((weights or {}).get(name, 1.0)))
            for name in self.models
        }
        self.candidate_beam_width = max(1, int(candidate_beam_width))
        self.consensus_bonus = max(0.0, float(consensus_bonus))
        if fusion_method not in ("noisy_or", "reciprocal_rank"):
            raise ValueError(f"unknown candidate fusion method: {fusion_method}")
        if not all(math.isfinite(weight) for weight in self.weights.values()):
            raise ValueError("candidate fusion weights must be finite")
        self.fusion_method = fusion_method
        self.top1_safe_enabled = bool(top1_safe_enabled)
        self.top1_anchor_model = (
            str(top1_anchor_model) if top1_anchor_model is not None else None
        )
        if self.top1_safe_enabled and self.top1_anchor_model is None:
            self.top1_anchor_model = next(
                (
                    name for name in self.models
                    if name.startswith("graph_template_models.")
                ),
                next(iter(self.models), None),
            )
        if (
            self.top1_safe_enabled
            and self.top1_anchor_model not in self.models
        ):
            raise ValueError(
                "top1_anchor_model is not present in fusion models: %s"
                % self.top1_anchor_model
            )
        self.top1_tie_epsilon = max(0.0, float(top1_tie_epsilon))
        self._stats = defaultdict(int)

    def _apply_top1_safe_ranking(self, merged):
        """Protect the anchor model and use other models only to break ties."""
        if not self.top1_safe_enabled or not merged:
            return merged
        anchor_name = self.top1_anchor_model
        anchor_rows = [
            row for row in merged
            if row["source_ranks"].get(anchor_name) == 1
        ]
        if not anchor_rows:
            self._stats["top1_safe_anchor_missing"] += 1
            return merged
        anchor = anchor_rows[0]
        anchor_score = float(anchor["source_scores"][anchor_name])
        tied_with_secondary = []
        for row in merged:
            source_score = row["source_scores"].get(anchor_name)
            if source_score is None:
                continue
            if anchor_score - float(source_score) > self.top1_tie_epsilon:
                continue
            secondary_ranks = [
                int(rank) for name, rank in row["source_ranks"].items()
                if name != anchor_name
            ]
            if secondary_ranks:
                tied_with_secondary.append(
                    (
                        min(secondary_ranks),
                        int(row["source_ranks"][anchor_name]),
                        row["reactants"],
                        row,
                    )
                )
        selected = (
            min(tied_with_secondary, key=lambda item: item[:3])[3]
            if tied_with_secondary else anchor
        )
        for row in merged:
            row["top1_safe"] = {
                "selected": row is selected,
                "policy": "anchor_score_then_secondary_tie_break",
                "anchor_model": anchor_name,
                "anchor_rank": row["source_ranks"].get(anchor_name),
                "anchor_score": row["source_scores"].get(anchor_name),
                "tie_epsilon": self.top1_tie_epsilon,
            }
        self._stats["top1_safe_applied"] += 1
        if selected is not anchor:
            self._stats["top1_safe_secondary_tie_breaks"] += 1
        return [selected] + [row for row in merged if row is not selected]

    @staticmethod
    def _records(result: Optional[Mapping[str, Any]], top_k: int):
        if not result:
            return []
        reactants = list(result.get("reactants") or ())
        scores = list(result.get("scores") or ())
        templates = list(result.get("templates", result.get("template")) or ())
        rows = []
        for index, reactant in enumerate(reactants[:top_k]):
            if index >= len(scores):
                break
            try:
                score = float(scores[index])
            except (TypeError, ValueError):
                continue
            if not math.isfinite(score):
                continue
            rows.append({
                "reactants": str(reactant),
                "score": max(1.0e-12, min(1.0, score)),
                "template": templates[index] if index < len(templates) else None,
                "rank": index + 1,
            })
        return rows

    def _fused_score(self, source_scores, source_ranks, selected_weight):
        if self.fusion_method == "reciprocal_rank":
            if selected_weight == 0.0:
                return 0.0
            return sum(
                self.weights[name] / rank
                for name, rank in source_ranks.items()
            ) / selected_weight

        remaining = math.prod(
            1.0 - min(0.999999, score * self.weights[name])
            for name, score in source_scores.items()
        )
        return 1.0 - remaining + self.consensus_bonus * math.log(len(source_scores))

    def run(
        self,
        target: str,
        topk: Optional[int] = None,
        select_models: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        requested = max(1, int(topk or self.candidate_beam_width))
        selected = set(select_models or self.models.keys())
        selected_weight = sum(
            weight for name, weight in self.weights.items() if name in selected
        )
        grouped: Dict[Tuple[str, ...], Dict[str, Any]] = {}
        failures = {}
        for name, model in self.models.items():
            if name not in selected:
                continue
            self._stats["model_calls"] += 1
            try:
                result = model.run(target, topk=requested)
            except TypeError as exc:
                if "topk" not in str(exc):
                    raise
                result = model.run(target)
            except Exception as exc:
                failures[name] = "%s: %s" % (type(exc).__name__, exc)
                self._stats["model_failures"] += 1
                continue
            rows = self._records(result, requested)
            self._stats["raw_candidates"] += len(rows)
            for row in rows:
                signature = precursor_signature(row["reactants"])
                if not signature:
                    continue
                item = grouped.setdefault(signature, {
                    "reactants": ".".join(signature),
                    "sources": [],
                    "source_scores": {},
                    "source_ranks": {},
                    "templates": [],
                })


                if name in item["source_ranks"]:
                    continue
                item["sources"].append(name)
                item["source_scores"][name] = row["score"]
                item["source_ranks"][name] = row["rank"]
                if row["template"] is not None:
                    item["templates"].append(row["template"])

        merged = []
        for item in grouped.values():
            if len(item["sources"]) > 1:
                self._stats["consensus_candidates"] += 1
            score = self._fused_score(
                item["source_scores"], item["source_ranks"], selected_weight
            )
            score = max(1.0e-12, min(0.999999, score))
            item["score"] = score
            item["cost"] = -math.log(score)
            merged.append(item)
        merged.sort(key=lambda row: (row["cost"], row["reactants"]))
        merged = self._apply_top1_safe_ranking(merged)
        width = max(requested, self.candidate_beam_width)
        merged = merged[:width]
        self._stats["fused_candidates"] += len(merged)
        return {
            "reactants": [row["reactants"] for row in merged],
            "scores": [row["score"] for row in merged],
            "costs": [row["cost"] for row in merged],
            "template": [
                row["templates"][0] if row["templates"] else None for row in merged
            ],
            "sources": [
                "CONSENSUS" if len(row["sources"]) > 1 else row["sources"][0]
                for row in merged
            ],
            "source_ranks": [min(row["source_ranks"].values()) for row in merged],
            "source_top_ks": [requested] * len(merged),
            "candidate_metadata": [{
                "sources": row["sources"],
                "fusion_method": self.fusion_method,
                "source_scores": row["source_scores"],
                "source_ranks": row["source_ranks"],
                "templates": row["templates"],
                "top1_safe": row.get("top1_safe"),
            } for row in merged],
            "fusion_failures": failures,
        }

    def cache_info(self) -> Dict[str, Any]:
        return dict(self._stats)


__all__ = ["PrecursorPredictionFusion", "precursor_signature"]
