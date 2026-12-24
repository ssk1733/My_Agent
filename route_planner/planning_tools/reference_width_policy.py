"""Repair policy calibrated directly on reference-step candidate recall."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping


SCHEMA_VERSION = "chem-reference-step-repair-v1"


class ReferenceExpansionWidthPolicy:
    def __init__(self, checkpoint: Mapping[str, Any], path: str | None = None):
        if checkpoint.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("incompatible reference repair schema")
        self.path = path
        self.base_top_k = int(checkpoint.get("base_top_k", 10))
        self.recommended_top_k = int(checkpoint["recommended_top_k"])
        self.max_top_k = int(checkpoint.get("max_top_k", self.recommended_top_k))
        if not self.base_top_k < self.recommended_top_k <= self.max_top_k:
            raise ValueError("invalid trained repair widths")
        self.training = dict(checkpoint.get("training") or {})

    @classmethod
    def load(cls, path: str) -> "ReferenceExpansionWidthPolicy":
        checkpoint_path = Path(path).expanduser()
        payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        return cls(payload, str(checkpoint_path))

    def next_top_k(self, current_top_k: int) -> int:
        current = int(current_top_k)
        if current >= self.recommended_top_k:
            return current
        return min(self.max_top_k, self.recommended_top_k)


__all__ = ["ReferenceExpansionWidthPolicy", "SCHEMA_VERSION"]
