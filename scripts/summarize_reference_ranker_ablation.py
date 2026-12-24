#!/usr/bin/env python3
"""Collect My_Agent TNNLS ablation summaries into CSV/JSON.

The runner writes three compatible result formats:

* evaluate_paroutes_route_search.py: solved_rate and search-efficiency fields;
* evaluate_uspto190_route_search.py: solved_rate and stock-closure fields;
* evaluate_paroutes_reference_ranking.py: route_top1/3/5/10 dictionaries.

This script does not recompute predictions.  It only reads completed JSON
summaries, preserving the exact protocol and configuration recorded by each
benchmark.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def _number(value: Any) -> Any:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value
    return value


def _row(path: Path, data: dict[str, Any], root: Path) -> dict[str, Any]:
    relative = path.relative_to(root).as_posix()
    parts = path.relative_to(root).parts
    condition = parts[-2] if len(parts) >= 2 else "unknown"
    dataset = data.get("dataset") or data.get("split") or "aggregate"

    row: dict[str, Any] = {
        "file": relative,
        "protocol": data.get("protocol"),
        "condition": data.get("condition") or condition,
        "dataset": dataset,
        "expected": data.get("expected_routes", data.get("expected_targets")),
        "processed": data.get("processed_routes", data.get("processed_targets")),
        "solved": data.get("solved_targets"),
        "success_rate": data.get("solved_rate", data.get("route_success_rate")),
        "mean_time_seconds": data.get("mean_time_seconds"),
        "total_time_seconds": data.get("total_time_seconds"),
        "model_calls": data.get("total_model_calls", data.get("total_model_queries")),
        "database_calls": data.get("total_database_calls"),
        "repair_events": data.get("total_local_repair_events", data.get("repair_queries")),
    }



    for k in (1, 3, 5, 10):
        strict = data.get(f"route_top{k}")
        if isinstance(strict, dict):
            row[f"top{k}_correct"] = strict.get("correct")
            row[f"top{k}_total"] = strict.get("total")
            row[f"top{k}_rate"] = strict.get("rate")
        else:
            row[f"top{k}_correct"] = data.get(f"top{k}_correct_routes")
            row[f"top{k}_total"] = data.get("processed_routes")
            row[f"top{k}_rate"] = data.get(f"top{k}_accuracy")


    row["model"] = data.get("model")
    row["device"] = data.get("device")
    row["improved_toolchain"] = data.get("improved_toolchain")
    row["source_file"] = data.get("references_file", data.get("target_file"))
    row["source_sha256"] = data.get("references_sha256")
    return {key: _number(value) for key, value in row.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    rows: list[dict[str, Any]] = []
    for path in sorted(root.rglob("summary.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue


        if "protocol" not in data:
            continue
        rows.append(_row(path, data, root))

    columns = [
        "file", "protocol", "condition", "dataset", "expected", "processed",
        "solved", "success_rate", "top1_correct", "top1_total", "top1_rate",
        "top3_correct", "top3_total", "top3_rate", "top5_correct", "top5_total",
        "top5_rate", "top10_correct", "top10_total", "top10_rate",
        "mean_time_seconds", "total_time_seconds", "model_calls", "database_calls",
        "repair_events", "model", "device", "improved_toolchain", "source_file",
        "source_sha256",
    ]
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(rows, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    print(json.dumps({"summary_files": len(rows), "output_csv": str(args.output_csv)}))


if __name__ == "__main__":
    main()
