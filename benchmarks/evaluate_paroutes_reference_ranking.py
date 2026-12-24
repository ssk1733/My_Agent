#!/usr/bin/env python3
"""Evaluate PaRoutes by forcing the hidden gold child after each ranked hit.

Each prediction is matched against the complete canonical precursor multiset.
The next reference node is expanded only after a hit; the route stops at its
first miss.  Route Top-k therefore requires every reference step to rank <= k.
This protocol is intentionally separate from open-stock route discovery.
"""

from __future__ import annotations


import sys as _sys
from pathlib import Path as _Path
_BOOT_ROOT = _Path(__file__).resolve().parents[1]
if str(_BOOT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_BOOT_ROOT))
for _pkg in sorted((_BOOT_ROOT / "models" / "backbones").iterdir(), reverse=True):
    if _pkg.is_dir():
        _value = str(_pkg)
        if _value in _sys.path:
            _sys.path.remove(_value)
        _sys.path.insert(0, _value)

import argparse
import hashlib
import json
import math
import statistics
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable, Mapping, Sequence

import torch
import yaml
from rdkit import Chem, RDLogger

from route_planner.planning_tools.search_session import RouteSearchSession
from route_planner.planning_tools.catalog_expansion import ModelAndCatalogExpansion
from route_planner.runtime.component_factory import (
    select_predictor_configs,
    resolve_predictor_paths,
    build_predictor_ensemble,
    build_precursor_predictor,
)
from route_planner.planning_tools.precursor_validation import PrecursorCandidateValidator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = Path(
    "/root/1/enzretro/enzretro-master/my_data/PaRoutes_multistep_test"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "paroutes_teacher_forced"
DEFAULT_DATABASE = PROJECT_ROOT / "data/runtime/enzyme_retro.db"
MODEL_NAME = "graph_template_models.uspto_full"
SEQUENCE_MODEL_NAME = "structure_sequence_models.biochemical_precursors"
TOP_K_VALUES = (1, 3, 5, 10)
CONDITIONS = ("db", "db_memory", "db_repair", "db_memory_repair")
PROTOCOL = "paroutes-chemenzy-reference-path-prefix-topk-v1"


def canonicalize_without_atom_maps(value: str | None) -> str:
    molecule = Chem.MolFromSmiles(str(value or ""))
    if molecule is None:
        raise ValueError(f"Invalid SMILES: {value!r}")
    for atom in molecule.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)


def precursor_key(values: Sequence[str]) -> str:
    """Return an order-independent canonical precursor multiset key."""
    components: list[str] = []
    for value in values:
        canonical = canonicalize_without_atom_maps(value)
        components.extend(item for item in canonical.split(".") if item)
    if not components:
        raise ValueError("A precursor set cannot be empty")
    return ".".join(sorted(components))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: expected an object")
            rows.append(value)
    return rows


def append_jsonl(path: Path, value: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
        handle.flush()


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, default=str)
        + "\n",
        encoding="utf-8",
    )


def load_completed(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    return {str(row["benchmark_id"]): row for row in read_jsonl(path)}


class ReferencePathTool:
    """Rank the same hybrid reaction-AND candidates used by the planner."""

    def __init__(
        self,
        model: Any,
        *,
        stock: set[str],
        database_path: Path,
        database_top_k: int,
        candidate_beam_width: int,
        memory_enabled: bool,
        memory_path: Path,
        local_repair_enabled: bool,
        repair_max_top_k: int,
        repair_rank_scale: float,
        repair_retry_growth: float,
        repair_min_increment: int,
        repair_max_attempts: int,
        validation_mode: str = "off",
    ) -> None:
        generator = ModelAndCatalogExpansion(
            model,
            starting_mols=stock,
            database_path=str(database_path),
            database_top_k=database_top_k,
            candidate_beam_width=candidate_beam_width,
        )
        if validation_mode != "off":
            generator = PrecursorCandidateValidator(generator, mode=validation_mode)
        self.controller = RouteSearchSession(
            generator,
            base_top_k=10,
            memory_enabled=memory_enabled,
            memory_path=str(memory_path),
            local_repair_enabled=local_repair_enabled,
            local_repair_max_top_k=repair_max_top_k,
            local_repair_rank_scale=repair_rank_scale,
            local_repair_retry_growth=repair_retry_growth,
            local_repair_min_increment=repair_min_increment,
            local_repair_max_attempts_per_node=repair_max_attempts,
            local_repair_max_total_repairs=100,
            local_repair_root=True,
        )
        self.local_repair_enabled = bool(local_repair_enabled)
        self.repair_max_attempts = int(repair_max_attempts)
        self.initial_top_k = 10
        self._case_steps: list[dict[str, Any]] = []

    def begin_case(self, target: str) -> int:
        self._case_steps = []
        self.initial_top_k = max(10, int(self.controller.start_search(target)))
        return self.initial_top_k

    def predict(self, target: str, top_k: int) -> dict[str, Any]:
        output = self.controller.predict_precursors(target, top_k=top_k) or {}
        reactants = list(output.get("reactants") or ())
        scores = list(output.get("scores") or ())
        templates = list(output.get("templates", output.get("template")) or ())
        sources = list(output.get("sources") or ())
        database_ids = list(output.get("database_reaction_ids") or ())
        metadata = list(output.get("candidate_metadata") or ())
        seen: set[str] = set()
        predictions: list[dict[str, Any]] = []
        for index, reactant in enumerate(reactants):
            if index >= len(scores):
                break
            key = precursor_key([str(reactant)])
            if key in seen:
                continue
            seen.add(key)
            predictions.append(
                {
                    "position": len(predictions) + 1,
                    "reactants": str(reactant),
                    "canonical_precursor_key": key,
                    "score": float(scores[index]),
                    "template": templates[index] if index < len(templates) else None,
                    "source": sources[index] if index < len(sources) else "MODEL",
                    "database_reaction_ids": (
                        database_ids[index] if index < len(database_ids) else []
                    ),
                    "metadata": metadata[index] if index < len(metadata) else {},
                }
            )
            if len(predictions) >= int(top_k):
                break
        return {"predictions": predictions}

    def record_hit(self, step: Mapping[str, Any], candidate: Mapping[str, Any]) -> None:
        self._case_steps.append(
            {
                "product": canonicalize_without_atom_maps(str(step["product_smiles"])),
                "precursors": [
                    canonicalize_without_atom_maps(str(value))
                    for value in step["precursor_smiles"]
                ],
                "template": candidate.get("template"),
                "source": candidate.get("source") or "MODEL",
                "database_reaction_ids": list(
                    candidate.get("database_reaction_ids") or ()
                ),
                "score": float(candidate.get("score") or 1.0e-12),
            }
        )

    def _reference_route(self) -> SimpleNamespace:
        """Build the small route interface consumed by memory.finish_search."""
        mols: list[str] = []
        children: list[list[int] | None] = []
        templates: list[Any] = []
        sources: list[str] = []
        database_ids: list[list[str]] = []
        costs: dict[int, float] = {}
        for step in self._case_steps:
            product_index = len(mols)
            mols.append(step["product"])
            children.append([])
            templates.append(step["template"])
            sources.append(step["source"])
            database_ids.append(step["database_reaction_ids"])
            costs[product_index] = -math.log(max(1.0e-12, step["score"]))
            for precursor in step["precursors"]:
                child_index = len(mols)
                mols.append(precursor)
                children.append(None)
                templates.append(None)
                sources.append("REFERENCE_LEAF")
                database_ids.append([])
                children[product_index].append(child_index)
        return SimpleNamespace(
            mols=mols,
            children=children,
            templates=templates,
            sources=sources,
            database_reaction_ids=database_ids,
            costs=costs,
        )

    def finish_case(self, success: bool) -> dict[str, Any]:
        route = self._reference_route() if success else None
        return self.controller.finish_search(success, (route, 0) if route else None)


def _find_hit(
    predictions: Sequence[Mapping[str, Any]], expected: str
) -> tuple[int | None, Mapping[str, Any] | None]:
    for item in predictions:
        if item["canonical_precursor_key"] == expected:
            return int(item["position"]), item
    return None, None


def unattempted_step(step: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "step_id": step.get("step_id"),
        "traversal_index": step.get("traversal_index"),
        "depth": step.get("depth"),
        "product_smiles": step.get("product_smiles"),
        "reference_precursor_smiles": list(step["precursor_smiles"]),
        "attempted": False,
        "hit_rank": None,
        "top_k_hits": {str(k): False for k in TOP_K_VALUES},
        "status": "not_attempted_after_previous_miss",
    }


def evaluate_reference_case(
    tool: ReferencePathTool, reference: Mapping[str, Any]
) -> dict[str, Any]:
    steps = list(reference.get("steps") or ())
    if not steps:
        raise ValueError("Reference route contains no reaction steps")
    initial_width = tool.begin_case(str(reference["target_smiles"]))
    results: list[dict[str, Any]] = []
    stopped_at: int | None = None
    parent_rank: int | None = None
    parent_width: int | None = None
    total_repair_queries = 0

    for position, step in enumerate(steps, 1):
        if stopped_at is not None:
            results.append(unattempted_step(step))
            continue
        product = canonicalize_without_atom_maps(str(step["product_smiles"]))
        expected = precursor_key([str(value) for value in step["precursor_smiles"]])
        started = time.monotonic()
        current_width = initial_width
        predictions = tool.predict(product, current_width)["predictions"]
        initial_hit_rank, candidate = _find_hit(predictions, expected)
        hit_rank = initial_hit_rank
        selected_width = current_width
        repair_events: list[dict[str, Any]] = []

        if hit_rank is None and tool.local_repair_enabled:
            for attempt in range(tool.repair_max_attempts):
                decision = tool.controller.repair_policy.decide(
                    current_top_k=current_width,
                    parent_rank=parent_rank,
                    parent_top_k=parent_width,
                    repair_attempt=attempt,
                    root=position == 1,
                )
                if decision.next_top_k <= current_width:
                    break
                predictions = tool.predict(
                    product, decision.next_top_k
                )["predictions"]
                hit_rank, candidate = _find_hit(predictions, expected)
                event = {
                    **decision.to_dict(),
                    "step_position": position,
                    "product_smiles": product,
                    "gold_hit_rank": hit_rank,
                    "gold_recovered": hit_rank is not None,
                    "candidate_count": len(predictions),
                }
                tool.controller.record_repair_event(event)
                repair_events.append(event)
                total_repair_queries += 1
                current_width = decision.next_top_k
                selected_width = current_width
                if hit_rank is not None:
                    break

        adaptive_hit = hit_rank is not None
        if adaptive_hit and candidate is not None:
            tool.record_hit(step, candidate)
            parent_rank = hit_rank
            parent_width = selected_width
        else:
            stopped_at = position
        results.append(
            {
                "step_id": step.get("step_id"),
                "traversal_index": step.get("traversal_index"),
                "depth": step.get("depth"),
                "product_smiles": product,
                "reference_precursor_smiles": list(step["precursor_smiles"]),
                "reference_precursor_key": expected,
                "terminal_precursors": list(step.get("terminal_precursors") or ()),
                "attempted": True,
                "initial_hit_rank": initial_hit_rank,
                "hit_rank": hit_rank,
                "adaptive_hit": adaptive_hit,
                "repaired": initial_hit_rank is None and adaptive_hit,
                "repair_attempts": repair_events,
                "selected_width": selected_width,
                "top_k_hits": {
                    str(k): hit_rank is not None and hit_rank <= k
                    for k in TOP_K_VALUES
                },
                "status": (
                    "matched_and_continue"
                    if initial_hit_rank is not None
                    else "repaired_and_continue"
                    if adaptive_hit
                    else "missed_and_stop"
                ),
                "prediction_count": len(predictions),
                "time_seconds": time.monotonic() - started,
                "candidates": predictions,
            }
        )

    attempted = [item for item in results if item["attempted"]]
    ranks = [item["hit_rank"] for item in attempted]
    adaptive_complete = stopped_at is None and len(attempted) == len(steps)
    route_top_k = {
        str(k): bool(
            adaptive_complete
            and all(rank is not None and rank <= k for rank in ranks)
        )
        for k in TOP_K_VALUES
    }
    metadata = tool.finish_case(adaptive_complete)
    return {
        "benchmark_id": reference["benchmark_id"],
        "split": reference["split"],
        "target_smiles": reference["target_smiles"],
        "reference_step_count": len(steps),
        "attempted_step_count": len(attempted),
        "matched_prefix_step_count": sum(
            bool(item.get("adaptive_hit")) for item in attempted
        ),
        "unattempted_after_miss": len(steps) - len(attempted),
        "stopped_at_step": stopped_at,
        "first_step_rank": results[0]["hit_rank"],
        "maximum_hit_rank": max(
            (rank for rank in ranks if rank is not None), default=None
        ),
        "adaptive_complete_reference_path": adaptive_complete,
        "route_top_k_hits": route_top_k,
        "step_top_k_hit_counts": {
            str(k): sum(bool(item["top_k_hits"][str(k)]) for item in results)
            for k in TOP_K_VALUES
        },
        "repaired_step_count": sum(
            bool(item.get("repaired")) for item in results
        ),
        "repair_query_count": total_repair_queries,
        "enhancements": metadata,
        "step_results": results,
    }


def fraction(correct: int, total: int) -> dict[str, Any]:
    return {
        "correct": correct,
        "total": total,
        "fraction": f"{correct}/{total}",
        "rate": correct / total if total else 0.0,
        "percent": 100.0 * correct / total if total else 0.0,
    }


def summarize(
    records: Iterable[Mapping[str, Any]],
    *,
    expected: int,
    split: str,
    condition: str,
    references_path: Path,
    device: str,
    improved: bool = False,
    predictors: Sequence[str] = (MODEL_NAME,),
) -> dict[str, Any]:
    rows = list(records)
    ok_rows = [row for row in rows if row.get("ok")]
    total_steps = sum(int(row.get("reference_step_count") or 0) for row in rows)
    attempted = sum(int(row.get("attempted_step_count") or 0) for row in rows)
    times = [float(row.get("time_seconds") or 0.0) for row in rows]
    failures = Counter(
        str(row.get("stopped_at_step"))
        for row in ok_rows
        if row.get("stopped_at_step") is not None
    )
    summary: dict[str, Any] = {
        "protocol": PROTOCOL,
        "split": split,
        "condition": condition,
        "model": (
            "directed graph template classifier + structure-aware sequence predictor fused predictors"
            if improved
            else "directed graph template classifier USPTO-full template classifier"
        ),
        "predictors": list(predictors),
        "improved_toolchain": bool(improved),
        "candidate_sources": {
            "graph_template_classifier": True,
            "structure_sequence": bool(improved),
            "local_database": True,
        },
        "search_semantics": {
            "representation": "reaction-AND candidates",
            "teacher_forced_gold_child": True,
            "continue_only_after_gold_hit": True,
            "free_mcts_trajectory_selection": False,
        },
        "matching": "exact canonical precursor multiset without atom maps",
        "references_file": str(references_path),
        "references_sha256": file_sha256(references_path),
        "device": device,
        "expected_routes": expected,
        "processed_routes": len(rows),
        "error_routes": len(rows) - len(ok_rows),
        "total_reference_steps": total_steps,
        "attempted_steps": attempted,
        "unattempted_after_miss": total_steps - attempted,
        "matched_prefix_steps": sum(
            int(row.get("matched_prefix_step_count") or 0) for row in ok_rows
        ),
        "adaptive_complete_routes": fraction(
            sum(
                bool(row.get("adaptive_complete_reference_path"))
                for row in ok_rows
            ),
            len(rows),
        ),
        "repaired_steps": sum(
            int(row.get("repaired_step_count") or 0) for row in ok_rows
        ),
        "repair_queries": sum(
            int(row.get("repair_query_count") or 0) for row in ok_rows
        ),
        "failure_step_counts": dict(
            sorted(failures.items(), key=lambda item: int(item[0]))
        ),
        "total_time_seconds": sum(times),
        "mean_time_seconds": statistics.fmean(times) if times else None,
    }
    for k in TOP_K_VALUES:
        summary[f"first_step_top{k}"] = fraction(
            sum(
                row.get("first_step_rank") is not None
                and int(row["first_step_rank"]) <= k
                for row in ok_rows
            ),
            len(rows),
        )
        summary[f"route_top{k}"] = fraction(
            sum(
                bool((row.get("route_top_k_hits") or {}).get(str(k)))
                for row in ok_rows
            ),
            len(rows),
        )
        summary[f"prefix_step_top{k}"] = fraction(
            sum(
                int((row.get("step_top_k_hit_counts") or {}).get(str(k), 0))
                for row in ok_rows
            ),
            total_steps,
        )
    return summary


def condition_flags(condition: str) -> tuple[bool, bool]:
    return "memory" in condition, "repair" in condition


def error_record(reference: Mapping[str, Any], exc: Exception) -> dict[str, Any]:
    total = int(reference.get("total_steps") or len(reference.get("steps") or ()))
    return {
        "benchmark_id": reference["benchmark_id"],
        "split": reference.get("split"),
        "target_smiles": reference.get("target_smiles"),
        "reference_step_count": total,
        "attempted_step_count": 0,
        "matched_prefix_step_count": 0,
        "unattempted_after_miss": total,
        "stopped_at_step": 1,
        "first_step_rank": None,
        "adaptive_complete_reference_path": False,
        "route_top_k_hits": {str(k): False for k in TOP_K_VALUES},
        "step_top_k_hit_counts": {str(k): 0 for k in TOP_K_VALUES},
        "repaired_step_count": 0,
        "repair_query_count": 0,
        "step_results": [],
        "ok": False,
        "error": {"type": type(exc).__name__, "message": str(exc)},
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--splits", nargs="+", choices=("n1", "n5"), default=("n1", "n5")
    )
    parser.add_argument(
        "--conditions", nargs="+", choices=CONDITIONS, default=CONDITIONS
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--database-path", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument("--database-top-k", type=int, default=20)
    parser.add_argument("--candidate-beam-width", type=int, default=40)
    parser.add_argument("--repair-max-top-k", type=int, default=100)
    parser.add_argument("--repair-rank-scale", type=float, default=1.0)
    parser.add_argument("--repair-retry-growth", type=float, default=1.5)
    parser.add_argument("--repair-min-increment", type=int, default=2)
    parser.add_argument("--repair-max-attempts", type=int, default=1)
    parser.add_argument(
        "--improved",
        action="store_true",
        help=(
            "Fuse directed graph template classifier with structure-aware sequence predictor and validate candidates; "
            "database, memory, and repair remain controlled by condition"
        ),
    )
    parser.add_argument("--fusion-beam-width", type=int, default=50)
    parser.add_argument(
        "--fusion-method", choices=("noisy_or", "reciprocal_rank"), default="noisy_or"
    )
    parser.add_argument(
        "--no-top1-safe",
        action="store_false",
        dest="top1_safe",
        help="Disable graph template classifier-anchored Top-1-safe fusion",
    )
    parser.add_argument("--top1-safe-tie-epsilon", type=float, default=1.0e-6)
    parser.set_defaults(top1_safe=True)
    parser.add_argument(
        "--validation-mode", choices=("off", "basic"), default="basic"
    )
    parser.add_argument("--sequence-augmentation", type=int, default=10)
    parser.add_argument("--sequence-beam-size", type=int, default=50)
    parser.add_argument("--sequence-max-top-k", type=int, default=50)
    parser.add_argument("--sequence-request-timeout", type=float, default=600.0)
    parser.add_argument(
        "--no-sequence-prefetch",
        action="store_true",
        help="Disable reference-node sequence model batch prefetch",
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument("--fresh", action="store_true")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.offset < 0 or (args.limit is not None and args.limit < 1):
        parser.error("offset must be non-negative and limit must be positive")
    if args.progress_every < 1 or args.repair_max_attempts < 1:
        parser.error("progress-every and repair-max-attempts must be positive")
    args.data_root = args.data_root.resolve()
    args.output_dir = args.output_dir.resolve()
    args.database_path = args.database_path.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    RDLogger.DisableLog("rdApp.*")

    config = yaml.safe_load(
        (PROJECT_ROOT / "configs/planner/route_planning.yaml").read_text()
    )
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    model_names = [MODEL_NAME]
    if args.improved:
        model_names.append(SEQUENCE_MODEL_NAME)
        sequence_config = config["one_step_model_configs"]["structure_sequence_models"][
            "biochemical_precursors"
        ]
        sequence_config["gpu"] = args.gpu
        sequence_config["augmentation"] = args.sequence_augmentation
        sequence_config["beam_size"] = max(
            args.sequence_beam_size, args.sequence_max_top_k, args.repair_max_top_k
        )
        sequence_config["max_top_k"] = max(
            args.sequence_max_top_k, args.repair_max_top_k
        )
        sequence_config["request_timeout"] = args.sequence_request_timeout
    selected, _, model_types = select_predictor_configs(
        model_names, config["one_step_model_configs"]
    )
    selected = resolve_predictor_paths(model_types, selected)
    print(
        json.dumps(
            {
                "event": "load_model",
                "device": str(device),
                "models": model_names,
                "improved": args.improved,
            }
        ),
        flush=True,
    )
    model_top_k = max(10, args.repair_max_top_k, args.sequence_max_top_k)
    if args.improved:
        model = build_predictor_ensemble(
            one_step_model_types=model_types,
            model_configs=selected,
            expansion_topk=model_top_k,
            device=device,
            use_filter=False,
            filter_path=None,
            keep_score=True,
            weights=[float(item.get("weight", 1.0)) for item in selected],
            fusion_enabled=True,
            fusion_beam_width=max(args.fusion_beam_width, model_top_k),
            fusion_consensus_bonus=0.05,
            fusion_method=args.fusion_method,
            fusion_top1_safe=args.top1_safe,
            fusion_anchor_model=MODEL_NAME,
            fusion_top1_tie_epsilon=args.top1_safe_tie_epsilon,
        )
    else:
        model = build_precursor_predictor(
            one_step_model_type=model_types[0],
            model_configs=selected[0],
            expansion_topk=model_top_k,
            device=device,
            use_filter=False,
            filter_path=None,
            keep_score=True,
        )
    write_json(
        args.output_dir / "run_config.json",
        {
            "protocol": PROTOCOL,
            "splits": list(args.splits),
            "conditions": list(args.conditions),
            "data_root": str(args.data_root),
            "database_path": str(args.database_path),
            "device": str(device),
            "strict_top_k_values": list(TOP_K_VALUES),
            "continuation": "gold precursor hit required at every reference step",
            "database_top_k": args.database_top_k,
            "candidate_beam_width": args.candidate_beam_width,
            "repair_max_top_k": args.repair_max_top_k,
            "improved": args.improved,
            "predictors": model_names,
            "fusion_beam_width": args.fusion_beam_width,
            "fusion_method": args.fusion_method if args.improved else None,
            "top1_safe": bool(args.improved and args.top1_safe),
            "top1_safe_anchor_model": MODEL_NAME if args.improved else None,
            "top1_safe_tie_epsilon": (
                args.top1_safe_tie_epsilon if args.improved else None
            ),
            "validation_mode": (
                args.validation_mode if args.improved else "off"
            ),
            "sequence_augmentation": args.sequence_augmentation if args.improved else None,
            "sequence_beam_size": args.sequence_beam_size if args.improved else None,
            "sequence_max_top_k": args.sequence_max_top_k if args.improved else None,
            "sequence_batch_prefetch": (
                args.improved and not args.no_sequence_prefetch
            ),
            "sequence_request_timeout": (
                args.sequence_request_timeout if args.improved else None
            ),
        },
    )

    all_summaries = []
    for condition in args.conditions:
        memory_enabled, repair_enabled = condition_flags(condition)
        for split in args.splits:
            references_path = args.data_root / f"{split}.references.jsonl"
            stock_path = args.data_root / f"{split}-official-stock.txt"
            references = read_jsonl(references_path)[args.offset :]
            if args.limit is not None:
                references = references[: args.limit]
            if args.improved and not args.no_sequence_prefetch:
                sequence_model = getattr(model, "models", {}).get(SEQUENCE_MODEL_NAME)
                if sequence_model is None or not hasattr(sequence_model, "predict_precursors_batch"):
                    raise RuntimeError(
                        "improved PaRoutes evaluation requires sequence model predict_precursors_batch"
                    )
                products = sorted({
                    canonicalize_without_atom_maps(str(step["product_smiles"]))
                    for reference in references
                    for step in list(reference.get("steps") or ())
                })
                prefetch_started = time.monotonic()
                print(
                    json.dumps(
                        {
                            "event": "sequence_prefetch_start",
                            "condition": condition,
                            "split": split,
                            "unique_products": len(products),
                            "top_k": model_top_k,
                        }
                    ),
                    flush=True,
                )
                sequence_model.predict_precursors_batch(products, topk=model_top_k)
                print(
                    json.dumps(
                        {
                            "event": "sequence_prefetch_complete",
                            "condition": condition,
                            "split": split,
                            "unique_products": len(products),
                            "elapsed_seconds": (
                                time.monotonic() - prefetch_started
                            ),
                        }
                    ),
                    flush=True,
                )
            stock = {
                canonicalize_without_atom_maps(line.strip())
                for line in stock_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            }
            output_dir = args.output_dir / condition / split
            output_dir.mkdir(parents=True, exist_ok=True)
            cases_path = output_dir / "cases.jsonl"
            summary_path = output_dir / "summary.json"
            memory_path = output_dir / "memory.sqlite"
            if args.fresh and any(
                path.exists() for path in (cases_path, summary_path, memory_path)
            ):
                raise FileExistsError(output_dir)
            completed = load_completed(cases_path)
            tool = ReferencePathTool(
                model,
                stock=stock,
                database_path=args.database_path,
                database_top_k=args.database_top_k,
                candidate_beam_width=args.candidate_beam_width,
                memory_enabled=memory_enabled,
                memory_path=memory_path,
                local_repair_enabled=repair_enabled,
                repair_max_top_k=args.repair_max_top_k,
                repair_rank_scale=args.repair_rank_scale,
                repair_retry_growth=args.repair_retry_growth,
                repair_min_increment=args.repair_min_increment,
                repair_max_attempts=args.repair_max_attempts,
                validation_mode=(
                    args.validation_mode if args.improved else "off"
                ),
            )
            for position, reference in enumerate(references, 1):
                benchmark_id = str(reference["benchmark_id"])
                if benchmark_id in completed:
                    continue
                started = time.monotonic()
                try:
                    record = {
                        "ok": True,
                        "error": None,
                        **evaluate_reference_case(tool, reference),
                    }
                except Exception as exc:
                    try:
                        tool.finish_case(False)
                    except Exception:
                        pass
                    record = error_record(reference, exc)
                record["time_seconds"] = time.monotonic() - started
                append_jsonl(cases_path, record)
                completed[benchmark_id] = record
                if position % args.progress_every == 0 or position == len(references):
                    rows = [
                        completed[str(item["benchmark_id"])]
                        for item in references
                        if str(item["benchmark_id"]) in completed
                    ]
                    current = summarize(
                        rows,
                        expected=len(references),
                        split=split,
                        condition=condition,
                        references_path=references_path,
                        device=str(device),
                        improved=args.improved,
                        predictors=model_names,
                    )
                    write_json(summary_path, current)
                    print(
                        json.dumps(
                            {
                                "event": "progress",
                                "condition": condition,
                                "split": split,
                                "processed": len(rows),
                                "selected": len(references),
                                "route_top10": current["route_top10"],
                            },
                            ensure_ascii=False,
                        ),
                        flush=True,
                    )
            rows = [completed[str(item["benchmark_id"])] for item in references]
            summary = summarize(
                rows,
                expected=len(references),
                split=split,
                condition=condition,
                references_path=references_path,
                device=str(device),
                improved=args.improved,
                predictors=model_names,
            )
            write_json(summary_path, summary)
            all_summaries.append(summary)
            print(
                json.dumps({"event": "complete", **summary}, ensure_ascii=False),
                flush=True,
            )
            if tool.controller.memory is not None:
                tool.controller.memory.close()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    write_json(args.output_dir / "combined_summary.json", all_summaries)


if __name__ == "__main__":
    main()
