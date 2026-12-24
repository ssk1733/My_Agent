"""Feature extraction and local inference for learned MCTS* repair.

The checkpoint deliberately uses JSON instead of pickle so loading an offline
policy never executes checkpoint-provided code.  Training and inference share
the ordered :data:`FEATURE_NAMES` schema below.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .expansion_width_policy import AdaptiveExpansionWidthPolicy, ExpansionWidthDecision


SCHEMA_VERSION = "chem-local-repair-v1"
TRIGGER_REASONS = (
    "no_candidate",
    "filtered_to_empty",
    "rollout_no_candidate",
    "no_frontier",
    "depth_limit",
    "backend_error",
)
SOURCES = ("MODEL", "DATABASE", "BOTH", "OTHER")

FEATURE_NAMES: Tuple[str, ...] = (
    "action_skip",
    *("trigger_%s" % value for value in TRIGGER_REASONS),
    "open_frontier_count",
    "iteration",
    "iterations_remaining",
    "queries_remaining",
    "queries_remaining_missing",
    "node_depth",
    "backtrack_distance",
    "node_open",
    "child_reaction_count",
    "solved_sibling_fraction",
    "solved_sibling_fraction_missing",
    *("incoming_source_%s" % value.lower() for value in SOURCES),
    "incoming_prior",
    "incoming_prior_missing",
    "selection_visits",
    "current_top_k",
    "parent_rank",
    "parent_rank_missing",
    "parent_top_k",
    "parent_top_k_missing",
    "proposed_top_k",
    "top_k_increment",
    "repair_attempts",
    "remaining_node_repairs",
    "remaining_total_repairs",
    "memory_sample_count",
    "memory_success_rate",
    "memory_success_rate_missing",
    "memory_adjustment",
    "memory_adjustment_missing",
)


class RepairPolicyCheckpointError(ValueError):
    """Raised when a learned-policy checkpoint cannot be safely used."""


@dataclass(frozen=True)
class RepairAction:
    """One stable repair choice and its already-computed rule decision."""

    kind: str
    node_id: Optional[int] = None
    next_top_k: Optional[int] = None
    backtrack_distance: int = 0
    decision: Optional[ExpansionWidthDecision] = None
    stable_id: Optional[str] = None

    @property
    def key(self) -> str:
        if self.kind == "skip":
            return "SKIP_REPAIR"
        location = self.stable_id or str(int(self.node_id))
        return "WIDEN:%s:%d" % (location, int(self.next_top_k))

    def to_dict(self) -> Dict[str, Any]:
        value = asdict(self)
        value["action_key"] = self.key
        value["decision"] = self.decision.to_dict() if self.decision else None
        return value


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float(default)
    return number if math.isfinite(number) else float(default)


def _siblings(node: Any) -> Tuple[float, float]:
    siblings = list(getattr(node, "sibling", ()) or ())
    if not siblings:
        return 0.0, 1.0
    return (
        sum(bool(getattr(item, "succ", False)) for item in siblings) / len(siblings),
        0.0,
    )


def extract_repair_action_features(
    action: RepairAction,
    node: Optional[Any],
    context: Mapping[str, Any],
) -> List[float]:
    """Return finite features in the exact persisted schema order."""
    trigger = str(context.get("trigger_reason") or "no_candidate")
    source = str(getattr(node, "incoming_source", None) or "OTHER").upper()
    if source not in SOURCES:
        source = "OTHER"
    query_remaining = context.get("queries_remaining")
    parent_rank = getattr(node, "incoming_candidate_rank", None) if node else None
    parent_top_k = getattr(node, "incoming_parent_top_k", None) if node else None
    incoming_prior = getattr(node, "incoming_prior", None) if node else None
    sibling_fraction, sibling_missing = _siblings(node) if node else (0.0, 1.0)
    memory_success = context.get("memory_success_rate")
    memory_adjustment = context.get("memory_adjustment")
    current_top_k = int(getattr(node, "expansion_top_k", 0) or 0) if node else 0
    proposed = int(action.next_top_k or current_top_k)

    values: Dict[str, float] = {
        "action_skip": float(action.kind == "skip"),
        "open_frontier_count": _finite(context.get("open_frontier_count")),
        "iteration": _finite(context.get("iteration")),
        "iterations_remaining": _finite(context.get("iterations_remaining")),
        "queries_remaining": _finite(query_remaining),
        "queries_remaining_missing": float(query_remaining is None),
        "node_depth": _finite(getattr(node, "depth", 0)),
        "backtrack_distance": _finite(action.backtrack_distance),
        "node_open": float(bool(getattr(node, "open", False))),
        "child_reaction_count": _finite(len(getattr(node, "children", ()) or ())),
        "solved_sibling_fraction": sibling_fraction,
        "solved_sibling_fraction_missing": sibling_missing,
        "incoming_prior": _finite(incoming_prior),
        "incoming_prior_missing": float(incoming_prior is None),
        "selection_visits": _finite(getattr(node, "selection_visits", 0)),
        "current_top_k": _finite(current_top_k),
        "parent_rank": _finite(parent_rank),
        "parent_rank_missing": float(parent_rank is None),
        "parent_top_k": _finite(parent_top_k),
        "parent_top_k_missing": float(parent_top_k is None),
        "proposed_top_k": _finite(proposed),
        "top_k_increment": _finite(max(0, proposed - current_top_k)),
        "repair_attempts": _finite(getattr(node, "repair_attempts", 0)),
        "remaining_node_repairs": _finite(context.get("remaining_node_repairs")),
        "remaining_total_repairs": _finite(context.get("remaining_total_repairs")),
        "memory_sample_count": _finite(context.get("memory_sample_count")),
        "memory_success_rate": _finite(memory_success),
        "memory_success_rate_missing": float(memory_success is None),
        "memory_adjustment": _finite(memory_adjustment),
        "memory_adjustment_missing": float(memory_adjustment is None),
    }
    values.update({"trigger_%s" % item: float(trigger == item) for item in TRIGGER_REASONS})
    values.update({
        "incoming_source_%s" % item.lower(): float(source == item)
        for item in SOURCES
    })
    return [_finite(values.get(name)) for name in FEATURE_NAMES]


def iter_ancestors(node: Any) -> Iterable[Tuple[Any, int]]:
    current = node
    distance = 0
    seen = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current, distance
        current = current.parent.parent if current.parent is not None else None
        distance += 1


def enumerate_repair_actions(
    failed_nodes: Sequence[Any],
    repair_policy: AdaptiveExpansionWidthPolicy,
    *,
    max_depth: int,
    max_attempts_per_node: int,
    remaining_total_repairs: int,
    repair_root: bool,
    max_locations: int = 3,
    attempted_action_keys: Optional[Iterable[str]] = None,
) -> Tuple[List[RepairAction], Dict[int, Any]]:
    """Enumerate deterministic SKIP/WIDEN choices for one trigger point."""
    actions: List[RepairAction] = [RepairAction("skip")]
    nodes: Dict[int, Any] = {}
    attempted = set(attempted_action_keys or ())
    locations: List[Tuple[Any, int]] = []
    seen_ids = set()
    ancestor_paths = [list(iter_ancestors(node)) for node in failed_nodes]
    max_path = max((len(path) for path in ancestor_paths), default=0)


    for distance in range(max_path):
        for path in ancestor_paths:
            if distance >= len(path):
                continue
            node, actual_distance = path[distance]
            if node.id in seen_ids:
                continue
            seen_ids.add(node.id)
            is_root = node.parent is None
            valid = (
                (repair_root or not is_root)
                and not node.is_known
                and not node.succ
                and node.depth <= max_depth
                and node.repair_attempts < max_attempts_per_node
                and not node.repair_exhausted
                and remaining_total_repairs > 0
            )
            if valid:
                locations.append((node, actual_distance))
                nodes[node.id] = node
                if len(locations) >= max_locations:
                    break
        if len(locations) >= max_locations:
            break

    for location_index, (node, distance) in enumerate(locations):
        stable_id = hashlib.sha256(("%s|%s|%s|%s" % (
            node.mol, node.depth, distance, location_index
        )).encode("utf-8")).hexdigest()[:16]
        current = int(node.expansion_top_k or repair_policy.base_top_k)
        rule = repair_policy.decide(
            current_top_k=current,
            parent_rank=node.incoming_candidate_rank,
            parent_top_k=node.incoming_parent_top_k,
            repair_attempt=node.repair_attempts,
            root=node.parent is None,
        )
        widths = {
            current + repair_policy.min_increment,
            rule.next_top_k,
            int(math.ceil(1.5 * rule.next_top_k)),
        }
        widths = {min(repair_policy.max_top_k, int(width)) for width in widths}
        for width in sorted(widths):
            if width <= current:
                continue
            decision = ExpansionWidthDecision(
                current_top_k=current,
                next_top_k=width,
                parent_rank=rule.parent_rank,
                parent_top_k=rule.parent_top_k,
                normalized_rank=rule.normalized_rank,
                repair_attempt=rule.repair_attempt,
                capped=(width >= repair_policy.max_top_k),
            )
            action = RepairAction(
                "widen", node.id, width, distance, decision, stable_id
            )
            if action.key not in attempted:
                actions.append(action)
    return actions, nodes


class RepairActionRanker:
    """Small fully-connected scorer loaded from a validated JSON checkpoint."""

    def __init__(self, checkpoint: Mapping[str, Any], path: Optional[str] = None):
        self.path = path
        if checkpoint.get("schema_version") != SCHEMA_VERSION:
            raise RepairPolicyCheckpointError("incompatible schema_version")
        names = tuple(checkpoint.get("feature_names") or ())
        if names != FEATURE_NAMES:
            raise RepairPolicyCheckpointError("feature_names/order do not match runtime")
        normalizer = checkpoint.get("normalization") or {}
        self.mean = self._vector(normalizer.get("mean"), "normalization.mean")
        self.scale = self._vector(normalizer.get("scale"), "normalization.scale")
        if np.any(self.scale <= 0):
            raise RepairPolicyCheckpointError("normalization.scale must be positive")
        model = checkpoint.get("model") or {}
        if model.get("type") != "mlp":
            raise RepairPolicyCheckpointError("model.type must be 'mlp'")
        self.w1 = np.asarray(model.get("w1"), dtype=float)
        self.b1 = np.asarray(model.get("b1"), dtype=float)
        self.w2 = np.asarray(model.get("w2"), dtype=float)
        self.b2 = _finite(model.get("b2"))
        width = len(FEATURE_NAMES)
        if self.w1.ndim != 2 or self.w1.shape[0] != width:
            raise RepairPolicyCheckpointError("w1 has incompatible dimensions")
        hidden = self.w1.shape[1]
        if self.b1.shape != (hidden,) or self.w2.shape not in ((hidden,), (hidden, 1)):
            raise RepairPolicyCheckpointError("hidden/output dimensions are incompatible")
        self.w2 = self.w2.reshape(hidden)
        arrays = (self.mean, self.scale, self.w1, self.b1, self.w2)
        if not all(np.all(np.isfinite(item)) for item in arrays) or not math.isfinite(self.b2):
            raise RepairPolicyCheckpointError("checkpoint contains non-finite values")

    @staticmethod
    def _vector(value: Any, name: str) -> np.ndarray:
        result = np.asarray(value, dtype=float)
        if result.shape != (len(FEATURE_NAMES),):
            raise RepairPolicyCheckpointError("%s has incompatible dimensions" % name)
        return result

    @classmethod
    def load(cls, path: str) -> "RepairActionRanker":
        checkpoint_path = Path(path).expanduser()
        try:
            payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise RepairPolicyCheckpointError("cannot read checkpoint: %s" % exc) from exc
        return cls(payload, str(checkpoint_path))

    def score_actions(self, feature_rows: Sequence[Sequence[float]]) -> List[float]:
        values = np.asarray(feature_rows, dtype=float)
        if values.ndim != 2 or values.shape[1] != len(FEATURE_NAMES):
            raise ValueError("feature matrix has incompatible dimensions")
        if not np.all(np.isfinite(values)):
            raise ValueError("feature matrix contains non-finite values")
        normalized = (values - self.mean) / self.scale
        hidden = np.tanh(normalized @ self.w1 + self.b1)
        scores = hidden @ self.w2 + self.b2
        if not np.all(np.isfinite(scores)):
            raise ValueError("policy produced non-finite scores")
        return [float(value) for value in scores]


__all__ = [
    "FEATURE_NAMES",
    "SCHEMA_VERSION",
    "RepairActionRanker",
    "RepairAction",
    "RepairPolicyCheckpointError",
    "extract_repair_action_features",
    "enumerate_repair_actions",
]
