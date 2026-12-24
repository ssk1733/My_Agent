#!/usr/bin/env python
"""Normalize repair manifests/replay outcomes into training JSONL.

The script accepts either one-row-per-action replay output or the JSONL files
written by the free-search benchmarks.  Benchmark rows expose decision
manifests; only actually selected actions have an observed trajectory outcome.
For supervised ranking, replay every manifest action with the same horizon and
feed those rows back through ``--format replay``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, Mapping

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from route_planner.planning_tools.learned_repair_policy import FEATURE_NAMES


def _canonical_target(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return text
    try:
        from rdkit import Chem

        molecule = Chem.MolFromSmiles(text)
        if molecule is None:
            return text
        for atom in molecule.GetAtoms():
            atom.SetAtomMapNum(0)
        return Chem.MolToSmiles(molecule, canonical=True)
    except ImportError:
        return text


def _split(target: str, train_fraction: float, validation_fraction: float) -> str:
    bucket = int(hashlib.sha256(target.encode("utf-8")).hexdigest()[:8], 16)
    value = bucket / float(0xFFFFFFFF)
    if value < train_fraction:
        return "train"
    if value < train_fraction + validation_fraction:
        return "validation"
    return "test"


def _finite_features(value: Any) -> list:
    if isinstance(value, Mapping):
        result = [value.get(name, 0.0) for name in FEATURE_NAMES]
    else:
        result = list(value or ())
    if len(result) != len(FEATURE_NAMES):
        raise ValueError(
            "expected %d ordered features, got %d"
            % (len(FEATURE_NAMES), len(result)))
    result = [float(item) for item in result]
    if not all(math.isfinite(item) for item in result):
        raise ValueError("features contain non-finite values")
    return result


def _read(paths: Iterable[Path]) -> Iterator[Dict[str, Any]]:
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if line.strip():
                    item = json.loads(line)
                    item["_source"] = "%s:%d" % (path, line_number)
                    yield item


def _benchmark_rows(case: Mapping[str, Any]) -> Iterator[Dict[str, Any]]:
    metadata = case.get("enhancements") or {}
    events = (metadata.get("local_repair") or {}).get("events") or ()
    target = str(case.get("target") or case.get("target_key") or "")
    for event in events:
        decision_id = event.get("decision_id")
        candidates = event.get("candidate_scores") or ()
        if not decision_id or not candidates:
            continue
        for candidate in candidates:
            selected = candidate.get("action_key") == event.get("selected_action")
            yield {
                "decision_id": "%s:%s" % (target, decision_id),
                "action_key": candidate.get("action_key"),
                "features": candidate.get("features"),
                "target_key": target,
                "success": bool(case.get("solved")) if selected else False,
                "extra_queries": int(event.get("query_increment", 0)),
                "model_calls": int(event.get("query_increment", 0)),
                "valid": bool(selected),
                "label_source": "selected_free_search_trajectory",
                "state_digest": event.get("state_digest"),
                "termination_reason": (
                    "route_found" if case.get("solved") else
                    metadata.get("termination_reason", "unsolved")),
                "replay_seed": case.get("seed", 100),
            }


def _normalize(
    row: Mapping[str, Any], train_fraction: float, validation_fraction: float,
) -> Dict[str, Any]:
    required = ("decision_id", "action_key", "features", "success")
    missing = [name for name in required if name not in row]
    if missing:
        raise ValueError("missing fields: %s" % ", ".join(missing))
    target = _canonical_target(row.get("target_key"))
    return {
        "decision_id": str(row["decision_id"]),
        "action_key": str(row["action_key"]),
        "replay_seed": int(row.get("replay_seed", 100)),
        "target_key": target,
        "split": str(row.get("split") or _split(
            target, train_fraction, validation_fraction)),
        "features": _finite_features(row["features"]),
        "success": bool(row["success"]),
        "added_candidates": int(row.get("added_candidates", 0)),
        "extra_queries": int(row.get("extra_queries", 0)),
        "model_calls": int(row.get("model_calls", 0)),
        "iterations": int(row.get("iterations", 0)),
        "elapsed_seconds": float(row.get("elapsed_seconds", 0.0)),
        "termination_reason": str(
            row.get("termination_reason") or "unsolved_within_horizon"),
        "route_fingerprint": row.get("route_fingerprint"),
        "state_digest": row.get("state_digest"),
        "experiment_config": row.get("experiment_config") or {},
        "valid": bool(row.get("valid", True)),
        "label_source": str(row.get("label_source") or "same_state_replay"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--diagnostics", type=Path)
    parser.add_argument("--format", choices=("replay", "benchmark"), default="replay")
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    args = parser.parse_args()
    if not 0 < args.train_fraction < 1:
        raise ValueError("train-fraction must be between zero and one")
    if not 0 <= args.validation_fraction < 1 - args.train_fraction:
        raise ValueError("validation-fraction leaves no test split")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    diagnostics_path = args.diagnostics or args.output.with_suffix(".diagnostics.jsonl")
    seen = {}
    decision_digests = {}
    written = invalid = 0
    with args.output.open("w", encoding="utf-8") as output, diagnostics_path.open(
        "w", encoding="utf-8") as diagnostics:
        for source_row in _read(args.input):
            candidates = (
                _benchmark_rows(source_row)
                if args.format == "benchmark" else (source_row,))
            for candidate in candidates:
                try:
                    row = _normalize(
                        candidate, args.train_fraction, args.validation_fraction)
                    key = (
                        row["decision_id"], row["action_key"], row["replay_seed"])
                    digest = row.get("state_digest")
                    previous_digest = decision_digests.get(row["decision_id"])
                    if digest and previous_digest and digest != previous_digest:
                        raise ValueError("state_digest mismatch within decision")
                    if digest:
                        decision_digests[row["decision_id"]] = digest
                    signature = json.dumps(row, sort_keys=True)
                    if key in seen:
                        if seen[key] != signature:
                            raise ValueError("conflicting duplicate replay row")
                        continue
                    seen[key] = signature
                    if not row["valid"]:
                        raise ValueError("row is marked invalid/unreplayed")
                    output.write(json.dumps(row, sort_keys=True) + "\n")
                    written += 1
                except Exception as exc:
                    diagnostics.write(json.dumps({
                        "source": source_row.get("_source"),
                        "error": str(exc),
                        "row": candidate,
                    }, sort_keys=True) + "\n")
                    invalid += 1
    print(json.dumps({
        "event": "repair_experience_collected",
        "output": str(args.output),
        "diagnostics": str(diagnostics_path),
        "valid_rows": written,
        "invalid_rows": invalid,
        "feature_count": len(FEATURE_NAMES),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
