#!/usr/bin/env python3
"""Reference-route, step-forced PaRoutes evaluation for My_Agent.

For every route, predict the next retrosynthetic step and compare the ranked
precursor set with the reference route.  On a hit, continue from the reference
precursors; on a miss, stop the route immediately.  A route is Top-k correct
only when every reference step is found within rank k.

The four ablations are evaluated independently:

* repair_memory: original graph template classifier + learned repair + memory
* repair:        original graph template classifier + learned repair
* memory:        original graph template classifier + memory
* base:          original graph template classifier only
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
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable

import torch
import yaml

from route_planner.planning_tools.search_session import RouteSearchSession
from route_planner.planning_tools.learned_repair_policy import extract_repair_action_features, enumerate_repair_actions
from route_planner.planning_tools.reference_width_policy import ReferenceExpansionWidthPolicy
from route_planner.runtime.component_factory import (
    select_predictor_configs,
    resolve_predictor_paths,
    build_precursor_predictor,
)
from route_planner.runtime.planning_helpers import canonicalize_smiles


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = Path(
    "/root/1/enzretro/enzretro-master/my_data/PaRoutes/backward"
)
MODEL_NAME = "graph_template_models.uspto_full"
VARIANTS = ("repair_memory", "repair", "memory", "base")
TOP_KS = (1, 3, 5, 10)


def canonical_precursors(smiles: str) -> str:
    """Use the same exact canonical-SMILES convention as prior PaRoutes tests."""
    return canonicalize_smiles(str(smiles or ""))


def route_steps(root: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten the single reference route in deterministic depth-first order."""
    steps: list[dict[str, Any]] = []

    def visit(molecule: dict[str, Any], depth: int) -> None:
        reactions = [
            child
            for child in molecule.get("children", ())
            if child.get("type") == "reaction"
        ]
        if not reactions:
            return
        if len(reactions) != 1:
            raise ValueError(
                f"reference molecule has {len(reactions)} reaction children"
            )
        reaction = reactions[0]
        precursors = [
            child
            for child in reaction.get("children", ())
            if child.get("type") == "mol"
        ]
        if not precursors:
            raise ValueError("reference reaction has no molecular precursors")
        precursor_smiles = [str(child["smiles"]) for child in precursors]
        steps.append(
            {
                "index": len(steps),
                "depth": depth,
                "target": str(molecule["smiles"]),
                "precursors": precursor_smiles,
                "precursor_smiles": ".".join(precursor_smiles),
                "precursor_canonical": canonical_precursors(
                    ".".join(precursor_smiles)
                ),
                "reaction_metadata": dict(reaction.get("metadata") or {}),
            }
        )
        for precursor in precursors:
            visit(precursor, depth + 1)

    visit(root, 0)
    return steps


def make_repair_node(step: dict[str, Any], current_top_k: int, attempts: int) -> Any:
    """Minimal MoleculeSearchNode-compatible view used by the production repair policy."""
    return SimpleNamespace(
        id=int(step["index"]) + 1,
        mol=step["target"],
        depth=int(step["depth"]),
        parent=None,
        is_known=False,
        succ=False,
        open=False,
        children=[],
        sibling=[],
        repair_attempts=int(attempts),
        repair_exhausted=False,
        expansion_top_k=int(current_top_k),
        incoming_candidate_rank=None,
        incoming_parent_top_k=None,
        incoming_source=None,
        incoming_prior=None,
        selection_visits=0,
    )


def select_learned_repair(
    controller: RouteSearchSession,
    step: dict[str, Any],
    *,
    current_top_k: int,
    repair_attempts: int,
    route_step_count: int,
) -> tuple[Any, list[dict[str, Any]]]:
    """Select the reference-step-supervised repair action."""
    reference_policy = getattr(controller, "reference_step_repair_policy", None)
    if reference_policy is not None:
        next_width = reference_policy.next_top_k(current_top_k)
        action = SimpleNamespace(
            kind="widen" if next_width > current_top_k else "skip",
            next_top_k=next_width,
            key=(
                f"REFERENCE_WIDEN:{current_top_k}:{next_width}"
                if next_width > current_top_k else "SKIP_REPAIR"
            ),
        )
        return action, [{"action_key": action.key, "score": 1.0}]
    node = make_repair_node(step, current_top_k, repair_attempts)
    actions, nodes = enumerate_repair_actions(
        [node],
        controller.repair_policy,
        max_depth=max(1, route_step_count),
        max_attempts_per_node=controller.local_repair_max_attempts_per_node,
        remaining_total_repairs=max(
            0, controller.local_repair_max_total_repairs - repair_attempts
        ),
        repair_root=controller.local_repair_root,
    )
    context = {
        "trigger_reason": "no_candidate",
        "open_frontier_count": 0,
        "iteration": int(step["index"]),
        "iterations_remaining": max(
            0, route_step_count - int(step["index"]) - 1
        ),
        "queries_remaining": controller.candidate_queries_remaining(),
        "remaining_total_repairs": max(
            0, controller.local_repair_max_total_repairs - repair_attempts
        ),
    }
    rows: list[list[float]] = []
    for action in actions:
        action_node = nodes.get(action.node_id)
        item_context = dict(context)
        item_context["remaining_node_repairs"] = (
            controller.local_repair_max_attempts_per_node
            - int(getattr(action_node, "repair_attempts", 0))
            if action_node is not None
            else 0
        )
        rows.append(extract_repair_action_features(action, action_node, item_context))

    policy = controller.learned_repair_policy
    if policy is None:

        selected_index = next(
            (index for index, action in enumerate(actions) if action.kind == "widen"),
            0,
        )
        scores = [0.0 for _ in actions]
    else:
        scores = policy.score_actions(rows)
        selected_index = max(range(len(actions)), key=lambda index: scores[index])
    scored = [
        {"action_key": action.key, "score": float(score)}
        for action, score in zip(actions, scores)
    ]
    return actions[selected_index], scored


def find_match(result: Any, gold: str, width: int) -> dict[str, Any]:
    reactants = list((result or {}).get("reactants") or ())[:width]
    scores = list((result or {}).get("scores") or ())[:width]
    templates = list(
        (result or {}).get("template", (result or {}).get("templates")) or ()
    )[:width]
    sources = list((result or {}).get("sources") or ())[:width]
    canonical = [canonical_precursors(value) for value in reactants]
    rank = next(
        (
            index + 1
            for index, prediction in enumerate(canonical)
            if prediction and prediction == gold
        ),
        None,
    )
    matched_index = rank - 1 if rank is not None else None
    return {
        "rank": rank,
        "prediction": (
            reactants[matched_index] if matched_index is not None else None
        ),
        "score": (
            float(scores[matched_index])
            if matched_index is not None and matched_index < len(scores)
            else None
        ),
        "template": (
            templates[matched_index]
            if matched_index is not None and matched_index < len(templates)
            else None
        ),
        "source": (
            sources[matched_index]
            if matched_index is not None and matched_index < len(sources)
            else "MODEL"
        ),
        "candidate_count": len(reactants),
        "top10_predictions": reactants[:10],
    }


def memory_route(matched_steps: Iterable[dict[str, Any]]) -> Any:
    """Build the small route view consumed by RouteSearchSession.finish."""
    mols: list[str] = []
    children: list[Any] = []
    templates: list[Any] = []
    sources: list[Any] = []
    database_ids: list[list[str]] = []
    costs: dict[int, float] = {}
    for step in matched_steps:
        target_index = len(mols)
        mols.append(step["target"])
        children.append([])
        templates.append(step.get("matched_template"))
        sources.append(step.get("matched_source") or "MODEL")
        database_ids.append([])
        score = step.get("matched_score")
        costs[target_index] = -math.log(max(1.0e-12, float(score or 1.0e-12)))
        prediction = str(step.get("matched_prediction") or "")
        for precursor in sorted(item for item in prediction.split(".") if item):
            child_index = len(mols)
            mols.append(precursor)
            children.append(None)
            templates.append(None)
            sources.append(None)
            database_ids.append([])
            children[target_index].append(child_index)
    return SimpleNamespace(
        mols=mols,
        children=children,
        templates=templates,
        sources=sources,
        database_reaction_ids=database_ids,
        costs=costs,
    )


def evaluate_route(
    controller: RouteSearchSession,
    route: dict[str, Any],
    route_index: int,
) -> dict[str, Any]:
    started = time.time()
    steps = route_steps(route)
    root_target = str(route["smiles"])
    initial_top_k = controller.start_search(root_target)
    evaluated: list[dict[str, Any]] = []
    complete = bool(steps)
    error = None
    repair_widened = 0
    repair_skipped = 0
    repaired_hits = 0

    try:
        for step in steps:
            current_width = int(initial_top_k)
            widths = [current_width]
            result = controller.predict_precursors(step["target"], top_k=current_width)
            match = find_match(result, step["precursor_canonical"], current_width)
            repair_event = None
            if match["rank"] is None and controller.local_repair_enabled:
                action, candidate_scores = select_learned_repair(
                    controller,
                    step,
                    current_top_k=current_width,
                    repair_attempts=0,
                    route_step_count=len(steps),
                )
                repair_event = {
                    "trigger_reason": "no_candidate",
                    "requested_mode": controller.requested_local_repair_mode,
                    "effective_mode": controller.effective_local_repair_mode,
                    "selected_action": action.key,
                    "candidate_scores": candidate_scores,
                }
                if action.kind == "widen":
                    repair_widened += 1
                    current_width = int(action.next_top_k)
                    widths.append(current_width)
                    result = controller.predict_precursors(step["target"], top_k=current_width)
                    match = find_match(
                        result, step["precursor_canonical"], current_width
                    )
                    repair_event["outcome"] = (
                        "reference_hit" if match["rank"] is not None else "miss"
                    )
                    if match["rank"] is not None:
                        repaired_hits += 1
                else:
                    repair_skipped += 1
                    repair_event["outcome"] = "skipped"
                controller.record_repair_event(repair_event)

            record = {
                "step_index": int(step["index"]),
                "depth": int(step["depth"]),
                "target": step["target"],
                "reference_precursors": step["precursor_smiles"],
                "reference_canonical": step["precursor_canonical"],
                "rank": match["rank"],
                "matched_prediction": match["prediction"],
                "matched_score": match["score"],
                "matched_template": match["template"],
                "matched_source": match["source"],
                "requested_widths": widths,
                "candidate_count": match["candidate_count"],
                "top10_predictions": match["top10_predictions"],
                "repair": repair_event,
            }
            evaluated.append(record)
            if match["rank"] is None:
                complete = False
                break
    except Exception as exc:
        complete = False
        error = f"{type(exc).__name__}: {exc}"

    max_rank = (
        max(int(step["rank"]) for step in evaluated)
        if complete and evaluated
        else None
    )
    route_view = memory_route(evaluated) if complete else None
    metadata = controller.finish_search(complete, (route_view, len(evaluated)))
    return {
        "index": route_index,
        "target": root_target,
        "reference_step_count": len(steps),
        "evaluated_step_count": len(evaluated),
        "complete": complete,
        "max_step_rank": max_rank,
        "topk": {
            str(k): bool(complete and max_rank is not None and max_rank <= k)
            for k in TOP_KS
        },
        "steps": evaluated,
        "repair_widened": repair_widened,
        "repair_skipped": repair_skipped,
        "repaired_hits": repaired_hits,
        "memory_biases_applied": int(
            metadata.get("memory", {}).get("candidate_biases_applied", 0)
        ),
        "model_calls": int(metadata.get("model_calls", 0)),
        "time_seconds": time.time() - started,
        "error": error,
    }


def make_summary(
    dataset: str,
    variant: str,
    records: list[dict[str, Any]],
    expected: int,
    files: dict[str, str],
    checkpoint: Path,
) -> dict[str, Any]:
    processed = len(records)
    counts = {
        k: sum(bool(record["topk"][str(k)]) for record in records)
        for k in TOP_KS
    }
    return {
        "protocol": "reference_route_step_forced_v1",
        "protocol_description": (
            "At each reference reaction, exact-match the ranked precursor set; "
            "on hit force the reference precursors and continue, on miss stop. "
            "Route Top-k requires every reference step rank <= k."
        ),
        "dataset": dataset,
        "variant": variant,
        "model": MODEL_NAME,
        "repair_enabled": variant in {"repair_memory", "repair"},
        "repair_mode": (
            "reference_step_supervised" if variant in {"repair_memory", "repair"} else "off"
        ),
        "repair_checkpoint": (
            str(checkpoint)
            if variant in {"repair_memory", "repair"}
            else None
        ),
        "memory_enabled": variant in {"repair_memory", "memory"},
        "memory_scope": (
            "offline_train_split_checkpoint_no_test_updates"
            if variant in {"repair_memory", "memory"}
            else None
        ),
        "memory_checkpoint": (
            str(checkpoint.parent / "trained_memory.json")
            if variant in {"repair_memory", "memory"}
            else None
        ),
        "route_file": files["routes"],
        "expected_routes": expected,
        "evaluated_routes": processed,
        "reference_steps": sum(
            int(record["reference_step_count"]) for record in records
        ),
        "evaluated_steps": sum(
            int(record["evaluated_step_count"]) for record in records
        ),
        "fully_traced_routes": sum(bool(record["complete"]) for record in records),
        "failed_routes": sum(not bool(record["complete"]) for record in records),
        "error_routes": sum(record["error"] is not None for record in records),
        **{f"top{k}_correct": counts[k] for k in TOP_KS},
        **{
            f"top{k}_accuracy": counts[k] / processed if processed else 0.0
            for k in TOP_KS
        },
        "repair_widened": sum(int(record["repair_widened"]) for record in records),
        "repair_skipped": sum(int(record["repair_skipped"]) for record in records),
        "repaired_step_hits": sum(int(record["repaired_hits"]) for record in records),
        "memory_biases_applied": sum(
            int(record["memory_biases_applied"]) for record in records
        ),
        "model_calls": sum(int(record["model_calls"]) for record in records),
        "total_time_seconds": sum(float(record["time_seconds"]) for record in records),
    }


def load_completed(path: Path) -> dict[int, dict[str, Any]]:
    completed: dict[int, dict[str, Any]] = {}
    if not path.exists():
        return completed
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                completed[int(record["index"])] = record
            except (json.JSONDecodeError, KeyError, ValueError) as exc:
                raise ValueError(f"invalid result at {path}:{line_number}") from exc
    return completed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets", nargs="+", choices=("n1", "n5"), default=("n1", "n5")
    )
    parser.add_argument(
        "--variants", nargs="+", choices=VARIANTS, default=VARIANTS
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "paroutes_multistep_forced",
    )
    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        default=PROJECT_ROOT / "models" / "search_guidance" / "reference_steps",
        help="Directory with per-dataset trained memory and reference repair checkpoints.",
    )
    parser.add_argument("--base-top-k", type=int, default=10)
    parser.add_argument("--repair-max-top-k", type=int, default=50)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.base_top_k < 10:
        raise ValueError("base-top-k must be at least 10 for Top-10 evaluation")
    if args.repair_max_top_k < args.base_top_k:
        raise ValueError("repair-max-top-k must be >= base-top-k")
    if args.limit is not None and args.limit < 1:
        raise ValueError("limit must be positive")
    if args.progress_every < 1:
        raise ValueError("progress-every must be positive")

    required_checkpoints = set()
    if any(variant in {"repair_memory", "repair"} for variant in args.variants):
        required_checkpoints.add("reference_repair.json")
    if any(variant in {"repair_memory", "memory"} for variant in args.variants):
        required_checkpoints.add("trained_memory.json")
    for dataset in args.datasets:
        for filename in sorted(required_checkpoints):
            checkpoint = args.checkpoint_root / dataset / filename
            if not checkpoint.is_file():
                raise FileNotFoundError(f"Required evaluation checkpoint is missing: {checkpoint}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "planner" / "route_planning.yaml").read_text()
    )
    device = torch.device(
        f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    )
    selected, _, model_types = select_predictor_configs(
        [MODEL_NAME], config["one_step_model_configs"]
    )
    selected = resolve_predictor_paths(model_types, selected)
    print(
        json.dumps({"event": "load_model", "model": MODEL_NAME, "device": str(device)}),
        flush=True,
    )
    load_started = time.time()
    model = build_precursor_predictor(
        one_step_model_type=model_types[0],
        model_configs=selected[0],
        expansion_topk=args.repair_max_top_k,
        device=device,
        use_filter=False,
        filter_path=None,
        keep_score=True,
    )
    print(
        json.dumps({"event": "model_loaded", "seconds": time.time() - load_started}),
        flush=True,
    )

    for dataset in args.datasets:
        route_path = args.data_root / dataset / "test.routes.json"
        if not route_path.is_file():
            raise FileNotFoundError(route_path)
        routes = json.loads(route_path.read_text(encoding="utf-8"))
        if not isinstance(routes, list):
            raise ValueError(f"{route_path} must contain a list")
        if args.limit is not None:
            routes = routes[: args.limit]
        model_dir = args.checkpoint_root / dataset
        checkpoint = model_dir / "reference_repair.json"
        memory_checkpoint = model_dir / "trained_memory.json"

        for variant in args.variants:
            variant_dir = args.output_dir / dataset / variant
            variant_dir.mkdir(parents=True, exist_ok=True)
            jsonl_path = variant_dir / "routes.jsonl"
            summary_path = variant_dir / "summary.json"
            memory_path = variant_dir / "memory.sqlite3"
            existing = jsonl_path.exists() or summary_path.exists() or memory_path.exists()
            if existing and not args.resume:
                raise FileExistsError(
                    f"results already exist under {variant_dir}; pass --resume to continue"
                )
            completed = load_completed(jsonl_path) if args.resume else {}
            controller = RouteSearchSession(
                model,
                base_top_k=args.base_top_k,
                memory_enabled=variant in {"repair_memory", "memory"},
                memory_path=str(memory_path),
                memory_candidate_weight=0.10,
                memory_min_observations=1,
                memory_top_k_increment=10,
                memory_max_top_k=args.repair_max_top_k,
                memory_ranker_checkpoint=(
                    str(memory_checkpoint)
                    if variant in {"repair_memory", "memory"}
                    else None
                ),
                memory_online_enabled=False,
                local_repair_enabled=variant in {"repair_memory", "repair"},
                local_repair_mode=(
                    "rule" if variant in {"repair_memory", "repair"} else "off"
                ),
                local_repair_checkpoint=None,
                local_repair_max_top_k=args.repair_max_top_k,
                local_repair_max_attempts_per_node=1,
                local_repair_max_total_repairs=10,
                local_repair_root=True,
                max_candidate_queries=None,
            )
            controller.reference_step_repair_policy = (
                ReferenceExpansionWidthPolicy.load(str(checkpoint))
                if variant in {"repair_memory", "repair"}
                else None
            )
            files = {"routes": str(route_path)}
            with jsonl_path.open("a", encoding="utf-8") as output:
                for index, route in enumerate(routes):
                    if index in completed:
                        continue
                    record = evaluate_route(controller, route, index)
                    output.write(
                        json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
                    )
                    output.flush()
                    completed[index] = record
                    processed = len([key for key in completed if key < len(routes)])
                    if processed % args.progress_every == 0 or processed == len(routes):
                        records = [
                            completed[key]
                            for key in sorted(completed)
                            if key < len(routes)
                        ]
                        summary = make_summary(
                            dataset,
                            variant,
                            records,
                            len(routes),
                            files,
                            checkpoint,
                        )
                        summary_path.write_text(
                            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                            encoding="utf-8",
                        )
                        print(
                            json.dumps(
                                {"event": "progress", **summary}, ensure_ascii=False
                            ),
                            flush=True,
                        )
            records = [
                completed[key] for key in sorted(completed) if key < len(routes)
            ]
            summary = make_summary(
                dataset, variant, records, len(routes), files, checkpoint
            )
            summary_path.write_text(
                json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            print(
                json.dumps({"event": "complete", **summary}, ensure_ascii=False),
                flush=True,
            )


if __name__ == "__main__":
    main()
