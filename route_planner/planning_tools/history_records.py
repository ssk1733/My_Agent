"""Minimal typed records used by the standalone ChemEnzy memory service."""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Mapping, Optional, Tuple


@dataclass(frozen=True)
class HistoryPrecursor:
    key: str

    def to_dict(self) -> Dict[str, Any]:
        return {"key": self.key, "canonical_smiles": self.key}


@dataclass(frozen=True)
class ReactionCandidate:
    target: HistoryPrecursor
    precursors: Tuple[HistoryPrecursor, ...]
    step_score: Optional[float] = None
    step_cost: Optional[float] = None
    source: str = "MODEL"
    template: Optional[str] = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        value = asdict(self)
        value["target"] = self.target.to_dict()
        value["precursors"] = [item.to_dict() for item in self.precursors]
        return value
