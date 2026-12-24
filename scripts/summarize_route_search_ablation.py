#!/usr/bin/env python3
"""Aggregate solved targets, routes and search effort for the ablation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def summarize(root: Path) -> dict:
    result = {
        "protocol": "tnnls-open-search-ablation-summary-v1",
        "paroutes": {},
        "uspto": {},
    }
    for dataset in ("paroutes", "uspto"):
        for variant_dir in sorted((root / dataset).glob("*")):
            if not variant_dir.is_dir():
                continue
            rows = []
            for path in sorted(variant_dir.glob("*/summary.json")):
                summary = json.loads(path.read_text(encoding="utf-8"))
                cases_path = path.parent / "cases.jsonl"
                route_count = summary.get("total_routes_found")
                if route_count is None and cases_path.exists():
                    route_count = 0
                    with cases_path.open(encoding="utf-8") as handle:
                        for line in handle:
                            if line.strip():
                                route_count += int(json.loads(line).get("routes_found") or 0)
                rows.append({
                    "split_or_seed": path.parent.name,
                    "expected": summary.get("expected_targets", summary.get("expected_routes")),
                    "processed": summary.get("processed_targets", summary.get("processed_routes")),
                    "solved": summary.get("solved_targets"),
                    "success_rate": summary.get("route_success_rate", summary.get("solved_rate")),
                    "routes_found": route_count,
                    "model_calls": summary.get("total_model_calls"),
                    "candidate_queries": summary.get("total_candidate_queries"),
                    "repair_events": summary.get("total_local_repair_events"),
                    "memory_writes": summary.get("total_memory_prediction_writes"),
                    "elapsed_seconds": summary.get("total_elapsed_seconds", summary.get("total_time_seconds")),
                    "source": str(path),
                })
            result[dataset][variant_dir.name] = rows
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = summarize(args.root)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
