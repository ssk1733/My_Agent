"""Optional candidate validation and forward-model hooks."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Callable, Dict, Mapping, Optional

from rdkit import Chem

from route_planner.reaction_catalog.molecule_comparison import canonicalize_smiles


class PrecursorValidationError(RuntimeError):
    pass


class PrecursorCandidateValidator:
    """Validate/rerank one-step candidates before tree expansion.

    ``basic`` performs deterministic molecular sanity checks.  ``forward_*``
    additionally requires a callable returning a score in [0, 1].  The class
    deliberately refuses to pretend that atom checks are a trained forward
    reaction model.
    """

    MODES = {"off", "basic", "forward_rerank", "forward_strict"}

    def __init__(
        self,
        model: Any,
        *,
        mode: str = "basic",
        forward_predictor: Optional[Callable[[str, str], float]] = None,
        threshold: float = 0.30,
        forward_weight: float = 0.50,
        max_precursors: int = 8,
    ) -> None:
        if mode not in self.MODES:
            raise ValueError("validation mode must be one of %s" % sorted(self.MODES))
        if mode.startswith("forward_") and forward_predictor is None:
            raise PrecursorValidationError(
                "%s requires an installed forward_predictor" % mode
            )
        self.model = model
        self.mode = mode
        self.forward_predictor = forward_predictor
        self.threshold = float(threshold)
        self.forward_weight = max(0.0, min(1.0, float(forward_weight)))
        self.max_precursors = max(1, int(max_precursors))
        self._stats = Counter()

    @staticmethod
    def _atom_counts(smiles: str) -> Optional[Counter]:
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            return None
        return Counter(atom.GetSymbol() for atom in molecule.GetAtoms())

    def validate_precursors(self, target: str, reactants: str) -> Dict[str, Any]:
        target_canonical = canonicalize_smiles(target)
        components = [item for item in str(reactants or "").split(".") if item]
        reasons = []
        canonical = []
        if not target_canonical:
            reasons.append("invalid_target")
        if not components:
            reasons.append("empty_precursors")
        if len(components) > self.max_precursors:
            reasons.append("too_many_precursors")
        for value in components:
            normalized = canonicalize_smiles(value)
            if not normalized:
                reasons.append("invalid_precursor")
            else:
                canonical.append(normalized)
        if target_canonical and target_canonical in canonical:
            reasons.append("identity_reaction")


        target_atoms = self._atom_counts(target_canonical) if target_canonical else None
        precursor_atoms = Counter()
        for value in canonical:
            precursor_atoms.update(self._atom_counts(value) or {})
        uncovered = {}
        if target_atoms:
            uncovered = {
                atom: count - precursor_atoms.get(atom, 0)
                for atom, count in target_atoms.items()
                if atom != "H" and count > precursor_atoms.get(atom, 0)
            }
        return {
            "valid": not reasons,
            "reasons": reasons,
            "canonical_reactants": ".".join(sorted(canonical)),
            "uncovered_target_atoms": uncovered,
        }

    def __getattr__(self, name):

        return getattr(self.model, name)

    def run(self, target: str, topk: Optional[int] = None) -> Dict[str, Any]:
        try:
            result = self.model.run(target, topk=topk)
        except TypeError as exc:
            if "topk" not in str(exc):
                raise
            result = self.model.run(target)
        if self.mode == "off" or not result:
            return result
        reactants = list(result.get("reactants") or ())
        scores = list(result.get("scores") or ())
        templates = list(result.get("templates", result.get("template")) or ())
        sources = list(result.get("sources") or ["MODEL"] * len(reactants))
        source_ranks = list(result.get("source_ranks") or range(1, len(reactants) + 1))
        source_top_ks = list(result.get("source_top_ks") or [topk or len(reactants)] * len(reactants))
        database_ids = list(result.get("database_reaction_ids") or [()] * len(reactants))
        original_metadata = list(result.get("candidate_metadata") or [{}] * len(reactants))
        rows = []
        for index, reactant in enumerate(reactants):
            if index >= len(scores):
                break
            self._stats["examined"] += 1
            validation = self.validate_precursors(target, reactant)
            if not validation["valid"]:
                self._stats["basic_rejected"] += 1
                continue
            score = max(1.0e-12, min(0.999999, float(scores[index])))
            forward_score = None
            if self.forward_predictor is not None:
                forward_score = max(0.0, min(1.0, float(
                    self.forward_predictor(validation["canonical_reactants"], target)
                )))
                if self.mode == "forward_strict" and forward_score < self.threshold:
                    self._stats["forward_rejected"] += 1
                    continue
                if self.mode == "forward_rerank":
                    score = (
                        (1.0 - self.forward_weight) * score
                        + self.forward_weight * forward_score
                    )
            metadata = (
                dict(original_metadata[index])
                if index < len(original_metadata) else {}
            )
            metadata.update({
                "validation": validation,
                "forward_score": forward_score,
            })
            rows.append({
                "reactants": validation["canonical_reactants"],
                "score": score,
                "template": templates[index] if index < len(templates) else None,
                "source": sources[index] if index < len(sources) else "MODEL",
                "source_rank": source_ranks[index] if index < len(source_ranks) else index + 1,
                "source_top_k": source_top_ks[index] if index < len(source_top_ks) else topk,
                "database_ids": database_ids[index] if index < len(database_ids) else (),
                "metadata": metadata,
            })
        rows.sort(key=lambda row: (
            0 if (
                (
                    row.get("metadata", {}).get("fusion_metadata", {})
                    .get("top1_safe") or {}
                ).get("selected")
            ) else 1,
            -row["score"],
            row["reactants"],
        ))
        self._stats["accepted"] += len(rows)
        return {
            "reactants": [row["reactants"] for row in rows],
            "scores": [row["score"] for row in rows],
            "costs": [-math.log(max(1.0e-12, row["score"])) for row in rows],
            "template": [row["template"] for row in rows],
            "sources": [row["source"] for row in rows],
            "source_ranks": [row["source_rank"] for row in rows],
            "source_top_ks": [row["source_top_k"] for row in rows],
            "database_reaction_ids": [row["database_ids"] for row in rows],
            "candidate_metadata": [row["metadata"] for row in rows],
        }

    def cache_info(self) -> Dict[str, Any]:
        validation = {"mode": self.mode, **dict(self._stats)}
        backend_fn = getattr(self.model, "cache_info", None)
        backend = dict(backend_fn() or {}) if callable(backend_fn) else {}
        return {**backend, "validation": validation}


__all__ = [
    "PrecursorValidationError",
    "PrecursorCandidateValidator",
]
