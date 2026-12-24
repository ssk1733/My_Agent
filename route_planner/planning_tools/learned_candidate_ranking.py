"""Trainable, split-safe candidate memory for reference-step retrosynthesis.

Unlike :mod:`memory`, which stores exact target/candidate outcomes online, this
module learns a general candidate scoring function from train-split reaction
steps.  Checkpoints are JSON-only and therefore safe to inspect and load.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence, Tuple

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors, Lipinski


SCHEMA_VERSION = "chem-trained-step-memory-v1"
FEATURE_NAMES: Tuple[str, ...] = (
    "template_log_odds",
    "template_log_support",
    "target_heavy_atoms",
    "precursor_heavy_atoms",
    "heavy_atom_delta",
    "heavy_atom_abs_delta",
    "precursor_components",
    "target_rings",
    "precursor_rings",
    "ring_delta",
    "target_hetero_atoms",
    "precursor_hetero_atoms",
    "hetero_delta",
    "molecular_weight_delta",
    "molecular_weight_abs_delta",
    "target_precursor_tanimoto",
    "fingerprint_retained",
    "fingerprint_added",
    "fingerprint_removed",
)


def _canonical_molecule(value: str) -> Chem.Mol:
    molecule = Chem.MolFromSmiles(str(value or ""))
    if molecule is None:
        raise ValueError("invalid SMILES: %s" % value)
    for atom in molecule.GetAtoms():
        atom.SetAtomMapNum(0)
    return molecule


def canonical_precursors(value: str) -> str:
    molecule = _canonical_molecule(value)
    return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)


def _fingerprint(molecule: Chem.Mol):
    return AllChem.GetMorganFingerprintAsBitVect(molecule, 2, nBits=512)


def _fraction(numerator: int, denominator: int) -> float:
    return float(numerator) / max(1.0, float(denominator))


def candidate_features(
    target: str,
    reactants: str,
    template: Any,
    template_stats: Mapping[str, Sequence[float]],
) -> list[float]:
    """Compute bounded chemistry and learned-template features for one candidate."""
    target_mol = _canonical_molecule(target)
    precursor_mol = _canonical_molecule(reactants)
    key = str(template or "")
    positive, total = template_stats.get(key, (0.0, 0.0))
    positive = float(positive)
    total = float(total)

    probability = (positive + 1.0) / (total + 2.0)
    template_log_odds = math.log(probability / max(1.0e-8, 1.0 - probability))

    target_heavy = int(target_mol.GetNumHeavyAtoms())
    precursor_heavy = int(precursor_mol.GetNumHeavyAtoms())
    target_rings = int(Lipinski.RingCount(target_mol))
    precursor_rings = int(Lipinski.RingCount(precursor_mol))
    target_hetero = int(Lipinski.NumHeteroatoms(target_mol))
    precursor_hetero = int(Lipinski.NumHeteroatoms(precursor_mol))
    weight_delta = float(Descriptors.MolWt(precursor_mol) - Descriptors.MolWt(target_mol))
    target_fp = _fingerprint(target_mol)
    precursor_fp = _fingerprint(precursor_mol)
    tanimoto = float(DataStructs.TanimotoSimilarity(target_fp, precursor_fp))
    target_bits = set(target_fp.GetOnBits())
    precursor_bits = set(precursor_fp.GetOnBits())
    retained = len(target_bits & precursor_bits)
    added = len(precursor_bits - target_bits)
    removed = len(target_bits - precursor_bits)
    components = len([item for item in str(reactants).split(".") if item])
    heavy_delta = precursor_heavy - target_heavy

    return [
        template_log_odds,
        math.log1p(total),
        target_heavy / 50.0,
        precursor_heavy / 50.0,
        heavy_delta / 20.0,
        abs(heavy_delta) / 20.0,
        components / 5.0,
        target_rings / 10.0,
        precursor_rings / 10.0,
        (precursor_rings - target_rings) / 5.0,
        target_hetero / 20.0,
        precursor_hetero / 20.0,
        (precursor_hetero - target_hetero) / 10.0,
        weight_delta / 200.0,
        abs(weight_delta) / 200.0,
        tanimoto,
        _fraction(retained, len(target_bits)),
        _fraction(added, len(precursor_bits)),
        _fraction(removed, len(target_bits)),
    ]


class LearnedPrecursorRanker:
    """JSON-checkpointed MLP candidate ranker with a calibrated base-score blend."""

    def __init__(self, checkpoint: Mapping[str, Any], path: str | None = None):
        if checkpoint.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("incompatible trained memory schema")
        if tuple(checkpoint.get("feature_names") or ()) != FEATURE_NAMES:
            raise ValueError("trained memory feature schema mismatch")
        self.path = path
        self.template_stats = {
            str(key): tuple(map(float, value))
            for key, value in (checkpoint.get("template_stats") or {}).items()
        }
        normalizer = checkpoint.get("normalization") or {}
        self.mean = np.asarray(normalizer.get("mean"), dtype=float)
        self.scale = np.asarray(normalizer.get("scale"), dtype=float)
        model = checkpoint.get("model") or {}
        self.w1 = np.asarray(model.get("w1"), dtype=float)
        self.b1 = np.asarray(model.get("b1"), dtype=float)
        self.w2 = np.asarray(model.get("w2"), dtype=float).reshape(-1)
        self.b2 = float(model.get("b2", 0.0))
        self.blend_weight = float(checkpoint.get("calibration", {}).get("blend_weight", 0.0))
        self.pool_top_k = int(checkpoint.get("calibration", {}).get("pool_top_k", 50))
        width = len(FEATURE_NAMES)
        if self.mean.shape != (width,) or self.scale.shape != (width,):
            raise ValueError("trained memory normalization dimensions are invalid")
        if self.w1.ndim != 2 or self.w1.shape[0] != width:
            raise ValueError("trained memory input dimensions are invalid")
        hidden = self.w1.shape[1]
        if self.b1.shape != (hidden,) or self.w2.shape != (hidden,):
            raise ValueError("trained memory hidden dimensions are invalid")
        arrays = (self.mean, self.scale, self.w1, self.b1, self.w2)
        if not all(np.all(np.isfinite(value)) for value in arrays):
            raise ValueError("trained memory contains non-finite parameters")
        if np.any(self.scale <= 0) or not math.isfinite(self.b2):
            raise ValueError("trained memory normalization/model is invalid")

    @classmethod
    def load(cls, path: str) -> "LearnedPrecursorRanker":
        checkpoint_path = Path(path).expanduser()
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        return cls(checkpoint, str(checkpoint_path))

    def learned_scores(
        self,
        target: str,
        reactants: Sequence[str],
        templates: Sequence[Any],
    ) -> np.ndarray:
        rows = np.asarray(
            [
                candidate_features(
                    target,
                    value,
                    templates[index] if index < len(templates) else None,
                    self.template_stats,
                )
                for index, value in enumerate(reactants)
            ],
            dtype=float,
        )
        normalized = (rows - self.mean) / self.scale
        hidden = np.tanh(normalized @ self.w1 + self.b1)
        return hidden @ self.w2 + self.b2

    def rerank(
        self,
        target: str,
        reactants: Sequence[str],
        scores: Sequence[float],
        templates: Sequence[Any],
    ) -> Dict[str, Any]:
        if not reactants:
            return {"order": [], "scores": [], "learned_scores": []}
        learned = self.learned_scores(target, reactants, templates)
        base = np.log(np.clip(np.asarray(scores, dtype=float), 1.0e-12, None))
        fused = base + self.blend_weight * learned
        order = sorted(range(len(reactants)), key=lambda index: (-fused[index], index))

        ordered = np.asarray([fused[index] for index in order], dtype=float)
        ordered -= np.max(ordered)
        probabilities = np.exp(np.clip(ordered, -40.0, 0.0))
        probabilities /= max(1.0e-12, float(np.sum(probabilities)))
        return {
            "order": order,
            "scores": probabilities.tolist(),
            "learned_scores": [float(learned[index]) for index in order],
        }


__all__ = [
    "FEATURE_NAMES",
    "SCHEMA_VERSION",
    "LearnedPrecursorRanker",
    "candidate_features",
    "canonical_precursors",
]
