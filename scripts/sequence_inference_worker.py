#!/usr/bin/env python
"""JSON-lines worker used by My_Agent's isolated structure-aware sequence predictor adapter."""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import traceback
from pathlib import Path


def emit(value):
    sys.__stdout__.write(json.dumps(value, ensure_ascii=False, default=str) + "\n")
    sys.__stdout__.flush()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--beam-size", type=int, default=50)
    parser.add_argument("--max-top-k", type=int, default=50)
    parser.add_argument("--augmentation", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=2024)
    args = parser.parse_args()

    project_root = str(Path(args.project_root).resolve())
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            from precursor_sequence_predictor import AugmentedPrecursorSequencePredictor

            predictor = AugmentedPrecursorSequencePredictor(
                Path(args.model_path),
                args.gpu,
                args.beam_size,
                args.max_top_k,
                batch_size=args.batch_size,
                augmentation=args.augmentation,
                seed=args.seed,
            )
        emit({"event": "ready", "predictor": dict(predictor.info())})
    except Exception as exc:
        emit({
            "event": "startup_error",
            "error": "%s: %s" % (type(exc).__name__, exc),
            "traceback": traceback.format_exc(),
        })
        return 2

    for line in sys.stdin:
        request = {}
        try:
            request = json.loads(line)
            action = request.get("action")
            if action == "shutdown":
                return 0
            if action not in {"predict", "predict_many"}:
                raise ValueError("unsupported action")
            top_k = max(
                1,
                min(int(request.get("top_k") or args.max_top_k), args.max_top_k),
            )
            if action == "predict":
                targets = [str(request.get("target_smiles") or "").strip()]
                if not targets[0]:
                    raise ValueError("target_smiles is required")
            else:
                targets = [
                    str(value or "").strip()
                    for value in list(request.get("target_smiles_list") or ())
                ]
                if not targets or any(not value for value in targets):
                    raise ValueError("target_smiles_list is required")
            with contextlib.redirect_stdout(sys.stderr):
                from precursor_sequence_predictor import canonicalize
                canonical_targets = [canonicalize(value) for value in targets]
                prediction_map = predictor.predict_many(
                    list(dict.fromkeys(canonical_targets))
                )

            def trim(value):
                output = dict(value or {})
                for field in ("reactants", "scores", "templates", "retrieved"):
                    if field in output:
                        output[field] = list(output[field])[:top_k]
                return output

            if action == "predict":
                emit({
                    "id": request.get("id"),
                    "ok": True,
                    "result": trim(prediction_map.get(canonical_targets[0])),
                })
            else:
                emit({
                    "id": request.get("id"),
                    "ok": True,
                    "results": [
                        {
                            "target_smiles": target,
                            "canonical_smiles": canonical,
                            "result": trim(prediction_map.get(canonical)),
                        }
                        for target, canonical in zip(targets, canonical_targets)
                    ],
                })
        except Exception as exc:
            emit({
                "id": request.get("id") if isinstance(request, dict) else None,
                "ok": False,
                "error": "%s: %s" % (type(exc).__name__, exc),
                "traceback": traceback.format_exc(),
            })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
