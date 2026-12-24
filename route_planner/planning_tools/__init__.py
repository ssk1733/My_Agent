"""Agent-callable prediction, search, memory, and repair extensions."""

from .precursor_fusion import PrecursorPredictionFusion
from .sequence_predictor_process import StructureSequenceProcessPredictor, StructureSequenceInferenceError
from .catalog_expansion import ModelAndCatalogExpansion
from .learned_repair_policy import RepairActionRanker, RepairAction
from .expansion_width_policy import AdaptiveExpansionWidthPolicy, ExpansionWidthDecision
from .search_history import RouteSearchHistory
from .observation_store import (
    ObservationRevisionConflict, ObservationKey, ToolObservationStore, ToolOutcome,
)
from .observation_actions import ToolExecutionEvent, build_observation_tools
from .search_profiles import SEARCH_PROFILES, resolve_search_profile
from .reference_width_policy import ReferenceExpansionWidthPolicy
from .tool_registry import AgentTool, PlanningToolRegistry
from .learned_candidate_ranking import LearnedPrecursorRanker
from .precursor_validation import PrecursorCandidateValidator

__all__ = [
    "AgentTool",
    "PrecursorPredictionFusion",
    "PrecursorCandidateValidator",
    "PlanningToolRegistry",
    "AdaptiveExpansionWidthPolicy",
    "StructureSequenceProcessPredictor",
    "StructureSequenceInferenceError",
    "ModelAndCatalogExpansion",
    "RepairActionRanker",
    "ExpansionWidthDecision",
    "RepairAction",
    "ReferenceExpansionWidthPolicy",
    "ObservationRevisionConflict",
    "ObservationKey",
    "ToolObservationStore",
    "RouteSearchHistory",
    "ToolExecutionEvent",
    "ToolOutcome",
    "build_observation_tools",
    "SEARCH_PROFILES",
    "LearnedPrecursorRanker",
    "resolve_search_profile",
]
