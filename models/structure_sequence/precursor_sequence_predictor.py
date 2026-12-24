#!/usr/bin/env python
"""Shared, batched structure-aware sequence predictor inference utilities for local benchmarks."""

from __future__ import annotations

import hashlib
import random
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from rdkit import Chem

from structure_aware_transformer.precursor_translation import build_structure_aware_translator
from structure_aware_transformer.data_utils.generate_edge_index import get_single_edge_index
from structure_aware_transformer.data_utils.src_aug_res_rerank import (
    atom_map_src_smi,
    atom_mapped_src_aug,
    canonicalize_smiles,
    compute_rank_rerank,
    rxn_mapper,
)


def canonicalize(value: str) -> str:
    molecule = Chem.MolFromSmiles(str(value or ""))
    if molecule is None:
        raise ValueError("Invalid SMILES: {!r}".format(value))
    for atom in molecule.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)


def precursor_key(values: Sequence[str]) -> str:
    components: list[str] = []
    for value in values:
        components.extend(item for item in canonicalize(value).split(".") if item)
    if not components:
        raise ValueError("A precursor set cannot be empty")
    return ".".join(sorted(components))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class AugmentedPrecursorSequencePredictor:
    """Persistent structure_aware_transformer with native 10x root augmentation/reranking."""

    def __init__(
        self,
        model_path: Path,
        gpu: int,
        beam_size: int,
        top_k: int,
        batch_size: int = 64,
        augmentation: int = 10,
        seed: int = 2024,
        mapper_chunk_size: int = 64,
    ) -> None:
        self.model_path = model_path.resolve()
        if not self.model_path.is_file():
            raise FileNotFoundError(str(self.model_path))
        self.gpu = int(gpu)
        self.beam_size = max(int(beam_size), int(top_k))
        self.top_k = int(top_k)
        self.batch_size = int(batch_size)
        self.augmentation = int(augmentation)
        self.seed = int(seed)
        self.mapper_chunk_size = int(mapper_chunk_size)
        self.cache: dict[str, dict[str, Any] | None] = {}
        self.node_queries = 0
        self.cache_hits = 0
        self.unique_inference_molecules = 0
        self.translate_calls = 0
        self.mapper_calls = 0
        random.seed(self.seed)
        np.random.seed(self.seed)
        previous_argv = sys.argv[:]
        try:
            sys.argv = ["sequence-inference"]
            started = time.monotonic()
            self.translator, self.opt = build_structure_aware_translator(
                str(self.model_path), self.beam_size, self.top_k, self.gpu >= 0
            )
            self.load_time_seconds = time.monotonic() - started
        finally:
            sys.argv = previous_argv
        self.opt.batch_size = self.batch_size

    def _map_products(self, products: Sequence[str]) -> list[str]:
        mapped: list[str] = []
        for start in range(0, len(products), self.mapper_chunk_size):
            chunk = list(products[start : start + self.mapper_chunk_size])
            try:
                results = rxn_mapper.get_attention_guided_atom_maps(
                    [value + ">>" + value for value in chunk]
                )
                if len(results) != len(chunk):
                    raise RuntimeError("RXNMapper output length mismatch")
                for product, result in zip(chunk, results):
                    mapped_rxn = str(result.get("mapped_rxn") or "")
                    mapped.append(
                        mapped_rxn.split(">>", 1)[0]
                        if ">>" in mapped_rxn
                        else atom_map_src_smi(product)
                    )
            except Exception:
                mapped.extend(atom_map_src_smi(value) for value in chunk)
            self.mapper_calls += 1
        return mapped

    def _parse_augmented_predictions(
        self, predictions: Sequence[Sequence[Any]]
    ) -> dict[str, Any] | None:
        canonical_predictions = [
            [canonicalize_smiles(str(value)) for value in row]
            for row in predictions
        ]
        ranked, rank_scores = compute_rank_rerank(
            canonical_predictions, self.top_k
        )
        reactants: list[str] = []
        raw_scores: list[float] = []
        seen: set[str] = set()
        for value, score in zip(ranked, rank_scores):
            try:
                canonical = canonicalize(str(value))
            except ValueError:
                continue
            key = precursor_key([canonical])
            if key in seen:
                continue
            seen.add(key)
            reactants.append(canonical)
            raw_scores.append(float(np.exp(float(score))))
            if len(reactants) >= self.top_k:
                break
        total = sum(raw_scores)
        if not reactants or total <= 0.0:
            return None
        return {
            "reactants": reactants,
            "scores": [value / total for value in raw_scores],
            "templates": [None for _ in reactants],
            "retrieved": [False for _ in reactants],
        }

    def predict_many(
        self, molecules: Sequence[str]
    ) -> dict[str, dict[str, Any] | None]:
        canonical = [canonicalize(value) for value in molecules]
        self.node_queries += len(canonical)
        missing: list[str] = []
        seen_missing: set[str] = set()
        for value in canonical:
            if value in self.cache:
                self.cache_hits += 1
            elif value not in seen_missing:
                seen_missing.add(value)
                missing.append(value)
        if missing:
            mapped = self._map_products(missing)
            augmented: list[str] = []
            for value in mapped:
                rows, _ = atom_mapped_src_aug(value, self.augmentation)
                if len(rows) != self.augmentation:
                    raise RuntimeError("sequence model augmentation count mismatch")
                augmented.extend(rows)
            edge_indices = [get_single_edge_index(value) for value in augmented]
            _, all_predictions = self.translator.translate(
                src=augmented,
                tgt=None,
                src_dir=self.opt.src_dir,
                batch_size=self.opt.batch_size,
                attn_debug=self.opt.attn_debug,
                edge_index=edge_indices,
            )
            expected = len(missing) * self.augmentation
            if len(all_predictions) != expected:
                raise RuntimeError(
                    "sequence model batch output length mismatch: {} != {}".format(
                        len(all_predictions), expected
                    )
                )
            for index, product in enumerate(missing):
                start = index * self.augmentation
                stop = start + self.augmentation
                self.cache[product] = self._parse_augmented_predictions(
                    all_predictions[start:stop]
                )
            self.unique_inference_molecules += len(missing)
            self.translate_calls += 1
        return {value: self.cache[value] for value in canonical}

    def info(self) -> Mapping[str, Any]:
        return {
            "model_path": str(self.model_path),
            "gpu": self.gpu,
            "beam_size": self.beam_size,
            "top_k": self.top_k,
            "batch_size": self.batch_size,
            "augmentation": self.augmentation,
            "seed": self.seed,
            "load_time_seconds": self.load_time_seconds,
            "node_queries": self.node_queries,
            "cache_hits": self.cache_hits,
            "unique_inference_molecules": self.unique_inference_molecules,
            "translate_calls": self.translate_calls,
            "mapper_calls": self.mapper_calls,
            "cache_entries": len(self.cache),
        }
