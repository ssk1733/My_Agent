"""Auditable search profiles available to ChemEnzy agent runtimes."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, Mapping, Optional


SEARCH_PROFILES = {
    "baseline": {
        "database_enabled": False,
        "memory_enabled": False,
        "local_repair_enabled": False,
        "candidate_fusion_enabled": False,
        "candidate_validation_mode": "off",
    },
    "fast": {
        "expansion_topk": 10,
        "iterations": 10,
        "max_depth": 6,
        "database_enabled": False,
        "memory_enabled": False,
        "local_repair_enabled": False,
        "candidate_fusion_enabled": False,
        "candidate_validation_mode": "basic",
        "value_mode": "depth",
    },
    "balanced": {
        "expansion_topk": 20,
        "iterations": 20,
        "max_depth": 10,
        "database_enabled": True,
        "memory_enabled": False,
        "local_repair_enabled": False,
        "candidate_fusion_enabled": True,
        "candidate_fusion_top1_safe": True,
        "candidate_fusion_top1_tie_epsilon": 1.0e-6,
        "candidate_validation_mode": "basic",
        "value_mode": "depth",
    },
    "high_coverage": {
        "expansion_topk": 20,
        "iterations": 50,
        "max_depth": 10,
        "database_enabled": True,
        "memory_enabled": True,
        "local_repair_enabled": True,
        "local_repair_mode": "rule",
        "local_repair_max_top_k": 50,
        "candidate_fusion_enabled": True,
        "candidate_fusion_beam_width": 50,
        "candidate_fusion_top1_safe": True,
        "candidate_fusion_top1_tie_epsilon": 1.0e-6,
        "candidate_validation_mode": "basic",
        "value_mode": "sequence_cost",
    },
    "strict": {
        "expansion_topk": 20,
        "iterations": 30,
        "max_depth": 10,
        "database_enabled": True,
        "memory_enabled": False,
        "local_repair_enabled": False,
        "candidate_fusion_enabled": True,
        "candidate_fusion_top1_safe": True,
        "candidate_fusion_top1_tie_epsilon": 1.0e-6,
        "candidate_validation_mode": "basic",
        "value_mode": "depth",
        "use_filter": True,
    },
}


PROFILE_OVERRIDE_KEYS = {
    "gpu", "expansion_topk", "iterations", "max_depth", "exclude_target",
    "keep_search", "memory_enabled", "memory_path", "memory_candidate_weight",
    "local_repair_enabled", "local_repair_mode", "local_repair_max_top_k",
    "database_enabled", "database_path", "database_top_k",
    "hybrid_candidate_beam_width", "candidate_fusion_enabled",
    "candidate_fusion_beam_width", "candidate_fusion_consensus_bonus",
    "candidate_fusion_method",
    "candidate_fusion_top1_safe", "candidate_fusion_anchor_model",
    "candidate_fusion_top1_tie_epsilon",
    "candidate_validation_mode", "candidate_validation_threshold",
    "value_mode", "sequence_cost_checkpoint", "sequence_cost_weight",
    "depth_value_weight", "sequence_augmentation", "sequence_beam_size",
    "sequence_max_top_k", "use_filter", "max_candidate_queries",
}


def resolve_search_profile(
    name: Optional[str], overrides: Optional[Mapping[str, Any]] = None
) -> Dict[str, Any]:
    profile_name = str(name or "baseline")
    if profile_name not in SEARCH_PROFILES:
        raise KeyError("unknown search profile: %s" % profile_name)
    output = deepcopy(SEARCH_PROFILES[profile_name])
    for key, value in dict(overrides or {}).items():
        if key not in PROFILE_OVERRIDE_KEYS:
            raise ValueError("profile override is not allowed: %s" % key)
        output[key] = value
    output["profile_name"] = profile_name
    return output


__all__ = ["PROFILE_OVERRIDE_KEYS", "SEARCH_PROFILES", "resolve_search_profile"]
