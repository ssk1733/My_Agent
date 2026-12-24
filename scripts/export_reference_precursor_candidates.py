#!/usr/bin/env python3
"""Collect graph template classifier hard candidates from PaRoutes train/validation reactions."""

from __future__ import annotations

import argparse
import json
import random
import runpy
import sys
import time
from pathlib import Path
from typing import Any

import torch
import yaml
from rdkit import RDLogger

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

runpy.run_path(str(PROJECT_ROOT / "sitecustomize.py"))

from route_planner.planning_tools.learned_candidate_ranking import canonical_precursors
from route_planner.runtime.component_factory import (
    select_predictor_configs,
    resolve_predictor_paths,
    build_precursor_predictor,
)


MODEL_NAME = "graph_template_models.uspto_full"
DEFAULT_DATA_ROOT = Path(
    "/root/1/enzretro/enzretro-master/my_data/PaRoutes/backward"
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def completed_indices(path: Path) -> set[int]:
    if not path.exists():
        return set()
    with path.open(encoding="utf-8") as handle:
        return {
            int(json.loads(line)["source_row_index"])
            for line in handle
            if line.strip()
        }


def selected_indices(size: int, limit: int | None, seed: int) -> list[int]:
    indices = list(range(size))
    if limit is not None and limit < size:
        random.Random(seed).shuffle(indices)
        indices = sorted(indices[:limit])
    return indices


def deduplicate(result: Any, width: int) -> list[dict[str, Any]]:
    output = result or {}
    reactants = list(output.get("reactants") or ())
    scores = list(output.get("scores") or ())
    templates = list(output.get("templates", output.get("template")) or ())
    seen = set()
    candidates = []
    for index, reactant in enumerate(reactants):
        if index >= len(scores):
            break
        try:
            canonical = canonical_precursors(str(reactant))
        except Exception:
            continue
        if not canonical or canonical in seen:
            continue
        seen.add(canonical)
        candidates.append(
            {
                "rank": len(candidates) + 1,
                "reactants": str(reactant),
                "canonical": canonical,
                "score": float(scores[index]),
                "template": templates[index] if index < len(templates) else None,
            }
        )
        if len(candidates) >= width:
            break
    return candidates


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=("n1", "n5"), default=("n1", "n5"))
    parser.add_argument("--splits", nargs="+", choices=("train", "val"), default=("train", "val"))
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-limit", type=int, default=6000)
    parser.add_argument("--val-limit", type=int)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--progress-every", type=int, default=250)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.top_k < 10 or args.progress_every < 1:
        raise ValueError("top-k must be >= 10 and progress-every must be positive")

    RDLogger.DisableLog("rdApp.*")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load((PROJECT_ROOT / "configs/planner/route_planning.yaml").read_text())
    selected, _, model_types = select_predictor_configs([MODEL_NAME], config["one_step_model_configs"])
    selected = resolve_predictor_paths(model_types, selected)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(json.dumps({"event": "load_model", "device": str(device)}), flush=True)
    model = build_precursor_predictor(
        one_step_model_type=model_types[0],
        model_configs=selected[0],
        expansion_topk=args.top_k,
        device=device,
        use_filter=False,
        filter_path=None,
        keep_score=True,
    )

    for dataset in args.datasets:
        for split in args.splits:
            source_path = args.data_root / dataset / f"{split}.reactions.jsonl"
            rows = [row for row in read_jsonl(source_path) if not row.get("error")]
            limit = args.train_limit if split == "train" else args.val_limit
            indices = selected_indices(len(rows), limit, args.seed + (0 if dataset == "n1" else 100))
            output_path = args.output_dir / dataset / f"{split}.candidates.jsonl"
            output_path.parent.mkdir(parents=True, exist_ok=True)
            if output_path.exists() and not args.resume:
                raise FileExistsError(f"{output_path} exists; use --resume")
            done = completed_indices(output_path) if args.resume else set()
            started = time.time()
            hit_counts = {10: 0, 20: 0, 30: 0, 50: 0}
            processed = 0
            with output_path.open("a", encoding="utf-8") as output:
                for selected_position, source_index in enumerate(indices, 1):
                    if source_index in done:
                        continue
                    row = rows[source_index]
                    product = str(row["x"])
                    gold = canonical_precursors(str(row["y"]))
                    error = None
                    candidates: list[dict[str, Any]] = []
                    try:
                        candidates = deduplicate(model.run(product, topk=args.top_k), args.top_k)
                    except Exception as exc:
                        error = f"{type(exc).__name__}: {exc}"
                    gold_rank = next(
                        (candidate["rank"] for candidate in candidates if candidate["canonical"] == gold),
                        None,
                    )
                    record = {
                        "dataset": dataset,
                        "split": split,
                        "source_file": str(source_path),
                        "source_row_index": source_index,
                        "reaction_key": row.get("reaction_key"),
                        "root_target": row.get("root_target"),
                        "step_index": row.get("step_index"),
                        "product": product,
                        "gold_precursors": str(row["y"]),
                        "gold_canonical": gold,
                        "gold_rank": gold_rank,
                        "candidate_count": len(candidates),
                        "candidates": candidates,
                        "error": error,
                    }
                    output.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                    output.flush()
                    done.add(source_index)
                    processed += 1
                    for width in hit_counts:
                        hit_counts[width] += int(gold_rank is not None and gold_rank <= width)
                    if selected_position % args.progress_every == 0 or selected_position == len(indices):
                        print(json.dumps({
                            "event": "progress",
                            "dataset": dataset,
                            "split": split,
                            "processed_this_run": processed,
                            "completed": len(done & set(indices)),
                            "selected": len(indices),
                            "elapsed_seconds": time.time() - started,
                            "run_hit_counts": hit_counts,
                        }), flush=True)


if __name__ == "__main__":
    main()
