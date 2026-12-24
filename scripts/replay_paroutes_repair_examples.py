#!/usr/bin/env python
"""Collect same-state free-search repair replays from PaRoutes train targets.

For each target this runner discovers the first repair trigger, restarts the
search from a cold mutable state for every legal action, verifies the decision
state digest, forces that action, and observes at most H further candidate
queries with subsequent repair triggers skipped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import runpy
import sys
from copy import deepcopy
import time
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import torch
import yaml
from rdkit import Chem, RDLogger

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
runpy.run_path(str(PROJECT_ROOT / "sitecustomize.py"))

from route_planner.planner_api import dirpath
from route_planner.runtime.component_factory import (
    select_predictor_configs,
    resolve_predictor_paths,
    build_route_search,
    build_precursor_predictor,
)


MODEL_NAME = "graph_template_models.uspto_full"
DEFAULT_DATA_ROOT = Path(
    "/root/1/enzretro/enzretro-master/my_data/PaRoutes/backward"
)


def canonicalize(value: str) -> str:
    molecule = Chem.MolFromSmiles(str(value).strip())
    if molecule is None:
        raise ValueError("invalid SMILES: %s" % value)
    for atom in molecule.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def append_jsonl(handle: Any, value: Mapping[str, Any]) -> None:
    handle.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
    handle.flush()


def completed_targets(*paths: Path) -> set:
    completed = set()
    for path in paths:
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if "target_index" in row:
                    completed.add(int(row["target_index"]))
    return completed


class PredictionTrace:
    """Replay only the immutable pre-decision one-step outputs."""

    def __init__(self, backend):
        self.backend = backend
        self.mode = "discovery"
        self.records = []
        self.prefix_length = 0
        self.position = 0

    def discover(self):
        self.mode = "discovery"
        self.records = []
        self.prefix_length = 0
        self.position = 0

    def freeze_prefix(self):
        self.prefix_length = len(self.records)

    def replay(self):
        self.mode = "replay"
        self.position = 0

    def run(self, target, topk=None):
        requested = None if topk is None else int(topk)
        if self.mode == "replay" and self.position < self.prefix_length:
            expected_target, expected_topk, result = self.records[self.position]
            self.position += 1
            if str(target) != expected_target or requested != expected_topk:
                raise ValueError("pre-decision model-call trace mismatch")
            return deepcopy(result)
        result = self.backend.run(target, topk=topk)
        if self.mode == "discovery":
            self.records.append((str(target), requested, deepcopy(result)))
        return result


class FirstTriggerReplaySelector:
    """Mutable callback consumed by search_mcts_star_routes's offline replay hook."""

    def __init__(self, horizon_queries: int, global_query_budget: int):
        self.horizon_queries = int(horizon_queries)
        self.global_query_budget = int(global_query_budget)
        self.controller = None
        self.trace = None
        self.mode = "discovery"
        self.expected: Optional[Dict[str, Any]] = None
        self.forced_action: Optional[str] = None
        self.manifest: Optional[Dict[str, Any]] = None
        self.queries_before_action: Optional[int] = None
        self.calls = 0

    def discover(self) -> None:
        self.trace.discover()
        self.mode = "discovery"
        self.expected = None
        self.forced_action = None
        self.manifest = None
        self.queries_before_action = None
        self.calls = 0

    def replay(self, manifest: Mapping[str, Any], action_key: str) -> None:
        self.trace.replay()
        self.mode = "replay"
        self.expected = dict(manifest)
        self.forced_action = str(action_key)
        self.manifest = None
        self.queries_before_action = None
        self.calls = 0

    def __call__(self, manifest: Mapping[str, Any]) -> str:
        self.calls += 1
        current = json.loads(json.dumps(manifest))
        if self.calls > 1:
            return "SKIP_REPAIR"
        if self.mode == "discovery":
            self.trace.freeze_prefix()
            self.manifest = current
            return "SKIP_REPAIR"
        if self.expected is None or self.forced_action is None:
            raise RuntimeError("replay selector is not configured")
        if current["decision_id"] != self.expected["decision_id"]:
            raise ValueError("decision_id mismatch during replay")
        if current["state_digest"] != self.expected["state_digest"]:
            differences = []
            for expected_row, current_row in zip(
                    self.expected.get("candidate_scores") or (),
                    current.get("candidate_scores") or ()):
                if expected_row != current_row:
                    differences.append({
                        "action_key": expected_row.get("action_key"),
                        "expected": expected_row,
                        "current": current_row,
                    })
                    break
            raise ValueError("state_digest mismatch during replay: %s" %
                             json.dumps({
                                 "expected_context": self.expected.get("context"),
                                 "current_context": current.get("context"),
                                 "first_action_difference": differences[:1],
                             }, sort_keys=True))
        actual_keys = [
            row["action_key"] for row in current.get("candidate_scores") or ()
        ]
        expected_keys = [
            row["action_key"]
            for row in self.expected.get("candidate_scores") or ()
        ]
        if actual_keys != expected_keys:
            raise ValueError("candidate action order mismatch during replay")
        self.manifest = current
        self.queries_before_action = int(self.controller._candidate_queries)
        self.controller.max_candidate_queries = min(
            self.global_query_budget,
            self.queries_before_action + self.horizon_queries,
        )
        return self.forced_action


def build_planner(
    stock: set,
    selector: FirstTriggerReplaySelector,
    *,
    device: torch.device,
    iterations: int,
    max_depth: int,
    expansion_topk: int,
    repair_max_top_k: int,
    max_candidate_queries: int,
    seed: int,
):
    config = yaml.safe_load(
        (PROJECT_ROOT / "configs/planner/route_planning.yaml").read_text()
    )
    selected, _, model_types = select_predictor_configs(
        [MODEL_NAME], config["one_step_model_configs"]
    )
    selected = resolve_predictor_paths(model_types, selected)
    one_step = build_precursor_predictor(
        one_step_model_type=model_types[0],
        model_configs=selected[0],
        expansion_topk=expansion_topk,
        device=device,
        use_filter=False,
        filter_path=None,
        keep_score=True,
    )
    traced_one_step = PredictionTrace(one_step)
    selector.trace = traced_one_step
    plan = build_route_search(
        one_step=traced_one_step,
        starting_mols=stock,
        expansion_topk=expansion_topk,
        value_fn=lambda _: 0.0,
        iterations=iterations,
        max_depth=max_depth,
        exclude_target=True,
        viz=False,
        viz_dir=None,
        search_strategy="MCTS_STAR",
        keep_search=False,
        memory_enabled=False,
        local_repair_enabled=True,
        local_repair_mode="rule",
        local_repair_max_top_k=repair_max_top_k,
        local_repair_max_attempts_per_node=1,
        local_repair_max_total_repairs=10,
        local_repair_root=True,
        max_candidate_queries=max_candidate_queries,
        database_enabled=False,
        source_aware_selection=False,
        mcts_random_seed=seed,
        repair_action_selector=selector,
    )
    selector.controller = plan.enhancement_controller
    return plan


def route_fingerprint(message: Any, solved: bool) -> Optional[str]:
    if not solved or not message or message[0] is None:
        return None
    payload = message[0].route_to_dict()
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), default=str
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("n1", "n5"), required=True)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--diagnostics", type=Path)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-decisions", type=int)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--max-depth", type=int, default=10)
    parser.add_argument("--expansion-topk", type=int, default=10)
    parser.add_argument("--repair-max-top-k", type=int, default=100)
    parser.add_argument("--max-candidate-queries", type=int, default=100)
    parser.add_argument("--horizon-queries", type=int, default=8)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.offset < 0 or (args.limit is not None and args.limit < 1):
        parser.error("offset must be non-negative and limit must be positive")
    if min(
        args.iterations,
        args.max_depth,
        args.expansion_topk,
        args.repair_max_top_k,
        args.max_candidate_queries,
        args.horizon_queries,
        args.progress_every,
    ) < 1:
        parser.error("search, budget, horizon, and progress values must be positive")

    RDLogger.DisableLog("rdApp.*")
    dataset_root = args.data_root.expanduser().resolve() / args.dataset
    targets_path = dataset_root / "train.targets.txt"
    stock_path = dataset_root / "stock.txt"
    targets = [
        canonicalize(line)
        for line in targets_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    indices = list(range(args.offset, len(targets)))
    if args.limit is not None:
        indices = indices[: args.limit]
    stock = {
        canonicalize(line)
        for line in stock_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }

    args.output = args.output.expanduser().resolve()
    diagnostics_path = (
        args.diagnostics.expanduser().resolve()
        if args.diagnostics
        else args.output.with_suffix(".diagnostics.jsonl")
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
    if not args.resume and (args.output.exists() or diagnostics_path.exists()):
        raise FileExistsError("output exists; use --resume or choose a new path")
    done = completed_targets(args.output, diagnostics_path) if args.resume else set()

    device = torch.device(
        "cuda:%d" % args.gpu if torch.cuda.is_available() else "cpu"
    )
    selector = FirstTriggerReplaySelector(
        args.horizon_queries, args.max_candidate_queries
    )
    print(json.dumps({
        "event": "load_model",
        "dataset": args.dataset,
        "device": str(device),
        "selected_targets": len(indices),
        "stock_size": len(stock),
    }), flush=True)
    plan = build_planner(
        stock,
        selector,
        device=device,
        iterations=args.iterations,
        max_depth=args.max_depth,
        expansion_topk=args.expansion_topk,
        repair_max_top_k=args.repair_max_top_k,
        max_candidate_queries=args.max_candidate_queries,
        seed=args.seed,
    )
    controller = plan.enhancement_controller
    experiment_config = {
        "dataset": args.dataset,
        "targets_path": str(targets_path),
        "targets_sha256": file_sha256(targets_path),
        "stock_path": str(stock_path),
        "stock_sha256": file_sha256(stock_path),
        "model": MODEL_NAME,
        "database_enabled": False,
        "memory_enabled": False,
        "iterations": args.iterations,
        "max_depth": args.max_depth,
        "expansion_topk": args.expansion_topk,
        "repair_max_top_k": args.repair_max_top_k,
        "max_candidate_queries": args.max_candidate_queries,
        "horizon_queries": args.horizon_queries,
        "seed": args.seed,
    }

    processed = decisions = rows = successes = invalid = 0
    mode = "a" if args.resume else "w"
    with args.output.open(mode, encoding="utf-8") as output, diagnostics_path.open(
        mode, encoding="utf-8"
    ) as diagnostics:
        for target_index in indices:
            if target_index in done:
                continue
            if args.max_decisions is not None and decisions >= args.max_decisions:
                break
            target = targets[target_index]
            processed += 1
            selector.discover()
            controller.max_candidate_queries = args.max_candidate_queries
            try:
                plan(target, target_index)
            except Exception as exc:
                append_jsonl(diagnostics, {
                    "target_index": target_index,
                    "target_key": target,
                    "stage": "discovery",
                    "error": "%s: %s" % (type(exc).__name__, exc),
                })
                invalid += 1
                continue
            manifest = selector.manifest
            if not manifest:
                append_jsonl(diagnostics, {
                    "target_index": target_index,
                    "target_key": target,
                    "stage": "discovery",
                    "error": "no_repair_trigger",
                })
                continue
            decisions += 1
            decision_key = "%s:%d:%s" % (
                args.dataset, target_index, manifest["decision_id"]
            )
            for candidate in manifest.get("candidate_scores") or ():
                action_key = str(candidate["action_key"])
                selector.replay(manifest, action_key)
                controller.max_candidate_queries = args.max_candidate_queries
                started = time.monotonic()
                try:
                    solved, message = plan(target, target_index)
                    metadata = dict(plan.last_metadata)
                    if selector.queries_before_action is None:
                        raise ValueError("target decision was not reached")
                    if selector.manifest is None:
                        raise ValueError("target decision manifest is missing")
                    query_base = int(selector.queries_before_action)
                    total_queries = int(metadata.get("candidate_queries") or 0)
                    total_model_calls = int(metadata.get("model_calls") or 0)
                    matching_event = next((
                        event
                        for event in (
                            (metadata.get("local_repair") or {}).get("events") or ()
                        )
                        if (
                            event.get("decision_id") == manifest["decision_id"]
                            and event.get("selected_action") == action_key
                        )
                    ), {})
                    record = {
                        "decision_id": decision_key,
                        "action_key": action_key,
                        "replay_seed": args.seed,
                        "state_digest": manifest["state_digest"],
                        "target_key": target,
                        "target_index": target_index,
                        "split": "train",
                        "features": candidate["features"],
                        "success": bool(solved),
                        "added_candidates": int(
                            matching_event.get("added_candidates") or 0
                        ),
                        "extra_queries": max(0, total_queries - query_base),
                        "model_calls": max(0, total_model_calls - query_base),
                        "iterations": int(message[1]) if message else 0,
                        "elapsed_seconds": round(
                            time.monotonic() - started, 6
                        ),
                        "termination_reason": (
                            "route_found"
                            if solved
                            else metadata.get(
                                "termination_reason",
                                "unsolved_within_horizon",
                            )
                        ),
                        "route_fingerprint": route_fingerprint(message, solved),
                        "experiment_config": experiment_config,
                        "valid": True,
                        "label_source": "same_state_free_search_replay",
                    }
                    append_jsonl(output, record)
                    rows += 1
                    successes += int(bool(solved))
                except Exception as exc:
                    append_jsonl(diagnostics, {
                        "target_index": target_index,
                        "target_key": target,
                        "decision_id": decision_key,
                        "action_key": action_key,
                        "stage": "replay",
                        "error": "%s: %s" % (type(exc).__name__, exc),
                    })
                    invalid += 1
            if processed % args.progress_every == 0:
                print(json.dumps({
                    "event": "progress",
                    "dataset": args.dataset,
                    "targets_processed": processed,
                    "decisions": decisions,
                    "rows": rows,
                    "successful_rows": successes,
                    "invalid": invalid,
                }), flush=True)

    summary = {
        "event": "complete",
        "dataset": args.dataset,
        "targets_selected": len(indices),
        "targets_processed": processed,
        "decisions": decisions,
        "rows": rows,
        "successful_rows": successes,
        "invalid": invalid,
        "output": str(args.output),
        "diagnostics": str(diagnostics_path),
        "experiment_config": experiment_config,
    }
    args.output.with_suffix(".summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
