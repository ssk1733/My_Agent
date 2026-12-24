#!/usr/bin/env python3
"""Prepare reproducible PaRoutes stock CSVs for the open-search ablation."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


def convert(source: Path, target: Path) -> dict:
    values = []
    seen = set()
    for line in source.read_text(encoding="utf-8").splitlines():
        value = line.strip()
        if value and value not in seen:
            seen.add(value)
            values.append(value)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["smiles"])
        writer.writerows([[value] for value in values])
    return {
        "source": str(source),
        "target": str(target),
        "unique_smiles": len(values),
        "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--paroutes-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    rows = [convert(
        args.paroutes_root / f"{split}-official-stock.txt",
        args.output_dir / f"{split}-official-stock.csv",
    ) for split in ("n1", "n5")]
    manifest = {"protocol": "tnnls-open-search-ablation-inputs-v1", "stocks": rows}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
