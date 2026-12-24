"""Framework-neutral tools exposed by a prepared ``RetrosynthesisPlanner``."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, Sequence

from route_planner.runtime.planning_helpers import canonicalize_smiles

from .search_profiles import SEARCH_PROFILES, resolve_search_profile
from .precursor_validation import PrecursorCandidateValidator
from .expansion_width_policy import AdaptiveExpansionWidthPolicy
from .observation_store import ToolObservationStore
from .observation_actions import (
    OBSERVATION_EXPERIENCE_TOOL_NAME,
    ToolExecutionEvent,
    build_observation_summary_tool,
    build_observation_tools,
)


@dataclass(frozen=True)
class AgentTool:
    name: str
    description: str
    handler: Callable[[Mapping[str, Any]], Mapping[str, Any]]

    def invoke(self, payload: Any) -> Dict[str, Any]:
        if isinstance(payload, str):
            payload = json.loads(payload)
        if not isinstance(payload, Mapping):
            raise ValueError("tool input must be a JSON object")
        return dict(self.handler(payload))

    def run(self, payload: Any) -> str:
        return json.dumps(self.invoke(payload), ensure_ascii=False, default=str)


class PlanningToolRegistry:
    """Expose planning, memory recall, and repair decisions to any agent runtime."""

    def __init__(self, planner: Any):
        self.planner = planner
        self._profile_cache = getattr(planner, "_agent_profile_cache", {})
        planner._agent_profile_cache = self._profile_cache
        self._sequence_cache = getattr(planner, "_agent_sequence_cache", {})
        self._tools = {
            tool.name: tool
            for tool in (
                AgentTool(
                    "plan_synthesis_route",
                    "Run local directed graph template classifier plus MCTS* AND-OR retrosynthesis. "
                    "Input: {\"target_smiles\": \"...\"}.",
                    self._plan_route,
                ),
                AgentTool(
                    "predict_precursors",
                    "Call the currently prepared fused one-step predictor. Input: "
                    "target_smiles and optional top_k.",
                    self._predict_precursors,
                ),
                AgentTool(
                    "fuse_precursor_predictions",
                    "Fuse directed graph template classifier, sequence model, and optional database candidates. "
                    "Input: target_smiles, predictors, top_k, and beam_width.",
                    self._fuse_predictions,
                ),
                AgentTool(
                    "predict_precursors_with_structure_sequence",
                    "Call isolated local structure-aware sequence predictor with native SMILES augmentation. "
                    "Input: target_smiles, top_k, and optional model_name.",
                    self._predict_with_structure_sequence,
                ),
                AgentTool(
                    "validate_precursor_candidates",
                    "Run deterministic molecule-level checks on precursor candidates. "
                    "Input: target_smiles and reactants or candidates.",
                    self._validate_candidates,
                ),
                AgentTool(
                    "check_stock_membership",
                    "Check exact canonical membership in the prepared commercial stock. "
                    "Input: smiles or target_smiles.",
                    self._check_stock_membership,
                ),
                AgentTool(
                    "estimate_search_cost",
                    "Evaluate the prepared search value heuristic for one molecule. "
                    "Input: smiles or target_smiles.",
                    self._estimate_search_cost,
                ),
                AgentTool(
                    "resolve_search_profile",
                    "List, resolve, or run auditable baseline/fast/balanced/"
                    "high_coverage/strict search profiles.",
                    self._resolve_profile_request,
                ),
                AgentTool(
                    "query_search_history",
                    "Inspect persistent local search memory. Input action=stats or "
                    "action=recall with target_smiles and optional limit.",
                    self._query_search_history,
                ),
                AgentTool(
                    "lookup_reaction_precursors",
                    "Query the packaged read-only enzymatic reaction SQLite database. "
                    "Input: target_smiles and optional top_k.",
                    self._lookup_catalog_precursors,
                ),
                AgentTool(
                    "calculate_repair_width",
                    "Calculate the bounded dynamic Top-k repair width from parent "
                    "candidate rank. This is also invoked automatically by search.",
                    self._calculate_repair_width,
                ),
            )
        }

    def register_observation_tools(
        self,
        memory: ToolObservationStore,
        *,
        task_id: str,
        tool_version: str,
        latest_event: Callable[[str], ToolExecutionEvent | None],
        history_task_ids: Sequence[str] = (),
    ) -> None:
        """Expose observation tools with evidence supplied by the task executor."""
        tools = build_observation_tools(
            memory,
            task_id=task_id,
            tool_version=tool_version,
            latest_event=latest_event,
            tool_factory=AgentTool,
        )
        experience_tool = None
        if history_task_ids:
            experience_tool = build_observation_summary_tool(
                memory,
                task_id=task_id,
                tool_version=tool_version,
                history_task_ids=history_task_ids,
                tool_factory=AgentTool,
            )
        self._tools.update((tool.name, tool) for tool in tools)
        if experience_tool is not None:
            self._tools[experience_tool.name] = experience_tool
        else:
            self._tools.pop(OBSERVATION_EXPERIENCE_TOOL_NAME, None)

    @property
    def tools(self):
        return list(self._tools.values())

    def invoke(self, name: str, payload: Any) -> Dict[str, Any]:
        if name not in self._tools:
            raise KeyError("unknown planning tool: %s" % name)
        return self._tools[name].invoke(payload)

    def _search_session(self):
        handle = getattr(self.planner, "plan_handle", None)
        if handle is None or not hasattr(handle, "enhancement_controller"):
            raise RuntimeError("call RetrosynthesisPlanner.initialize_search() before using agent tools")
        return handle.enhancement_controller

    @staticmethod
    def _selected_predictors(planner: Any):
        return [
            str(config.get("model_full_name"))
            for config in getattr(planner, "selected_one_step_model_configs", ())
            if config.get("model_full_name")
        ]

    @staticmethod
    def _normalize_predictors(values):
        aliases = {
            "graph_template": "graph_template_models.uspto_full",
            "structure_sequence": "structure_sequence_models.biochemical_precursors",
            "bionavi": "sequence_ensemble_models.bionav_one_step",
        }
        if values is None:
            return None
        if isinstance(values, str):
            values = [values]
        return [aliases.get(str(value).lower(), str(value)) for value in values]

    def _get_profile_planner(self, resolved, predictors=None):
        predictor_names = self._normalize_predictors(predictors)
        if predictor_names is None:
            predictor_names = self._selected_predictors(self.planner)
        if not predictor_names:
            raise RuntimeError("no one-step predictor is selected")
        stock_names = list(getattr(self.planner, "selected_stock_names", ()))
        if not stock_names:
            raise RuntimeError(
                "the prepared planner does not expose its selected stock; "
                "call select_stock/select_stocks before initialize_search"
            )
        config = deepcopy(self.planner.config)
        for key, value in resolved.items():
            if key != "profile_name":
                config[key] = value
        for predictor_name in predictor_names:
            if not predictor_name.startswith("structure_sequence_models."):
                continue
            model_name = predictor_name.split(".", 1)[1]
            sequence_config = config["one_step_model_configs"]["structure_sequence_models"][model_name]
            if int(config.get("gpu", -1)) >= 0:
                sequence_config["gpu"] = int(config["gpu"])
            option_map = {
                "sequence_augmentation": "augmentation",
                "sequence_beam_size": "beam_size",
                "sequence_max_top_k": "max_top_k",
            }
            for profile_key, model_key in option_map.items():
                if profile_key in resolved:
                    sequence_config[model_key] = int(resolved[profile_key])
        if config.get("memory_enabled") and not config.get("memory_path"):
            memory_dir = Path(__file__).resolve().parents[2] / "results" / "agent_profiles"
            memory_dir.mkdir(parents=True, exist_ok=True)
            config["memory_path"] = str(
                memory_dir / ("%s.memory.sqlite" % resolved["profile_name"])
            )
        key = json.dumps({
            "profile": resolved,
            "predictors": predictor_names,
            "stocks": stock_names,
        }, sort_keys=True, default=str)
        if key in self._profile_cache:
            return self._profile_cache[key]

        from route_planner.planner_api import RetrosynthesisPlanner

        configured = RetrosynthesisPlanner(config)
        if len(stock_names) == 1:
            configured.select_stock(stock_names[0])
        else:
            configured.select_stocks(stock_names)
        configured.select_precursor_predictors(predictor_names)
        configured.initialize_search(
            prepare_easifa=False,
            prepare_condition_predictor=False,
            prepare_enzyme_recommander=False,
        )
        configured.active_agent_profile = dict(resolved)
        self._profile_cache[key] = configured
        return configured

    def _plan_route(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        target = str(payload.get("target_smiles") or payload.get("target") or "").strip()
        if not target:
            raise ValueError("target_smiles is required")
        profile_name = payload.get("profile")
        predictors = payload.get("predictors")
        overrides = payload.get("overrides")
        active_planner = self.planner
        resolved = None
        if profile_name is not None or predictors is not None or overrides:
            resolved = resolve_search_profile(profile_name, overrides)
            active_planner = self._get_profile_planner(
                resolved, predictors=predictors)
        result = active_planner.plan_route(target)
        metadata = dict(getattr(active_planner.plan_handle, "last_metadata", {}))
        response = {
            "ok": result is not None,
            "target_smiles": target,
            "profile": resolved,
            "predictors": self._selected_predictors(active_planner),
            "enhancements": metadata,
        }
        if result is not None:
            response["result"] = result
        return response

    @staticmethod
    def _target(payload):
        target = str(
            payload.get("target_smiles")
            or payload.get("target")
            or payload.get("smiles")
            or ""
        ).strip()
        if not target:
            raise ValueError("target_smiles is required")
        return target

    def _predict_precursors(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        target = self._target(payload)
        top_k = max(1, int(payload.get("top_k", 20)))
        generator = self._search_session().one_step
        try:
            result = generator.run(target, topk=top_k)
        except TypeError as exc:
            if "topk" not in str(exc):
                raise
            result = generator.run(target)
        result = dict(result or {})
        return {
            "ok": bool(result.get("reactants")),
            "target_smiles": target,
            "top_k": top_k,
            "candidate_count": len(result.get("reactants") or ()),
            "result": result,
        }

    def _configure_structure_sequence_predictor(self, payload):
        model_name = str(payload.get("model_name") or "biochemical_precursors")
        configurations = self.planner.one_step_model_configs.get(
            "structure_sequence_models", {})
        if model_name not in configurations:
            raise KeyError("unknown structure sequence model: %s" % model_name)
        config = deepcopy(configurations[model_name])
        for key in ("gpu", "augmentation", "beam_size", "max_top_k",
                    "batch_size", "startup_timeout", "request_timeout"):
            if key in payload:
                config[key] = payload[key]
        config["model_full_name"] = "structure_sequence_models.%s" % model_name
        key = json.dumps(config, sort_keys=True, default=str)
        if key not in self._sequence_cache:
            from route_planner.runtime.component_factory import (
                resolve_predictor_paths, build_precursor_predictor,
            )
            config = resolve_predictor_paths(
                ["structure_sequence_models"], [config])[0]
            self._sequence_cache[key] = build_precursor_predictor(
                one_step_model_type="structure_sequence_models",
                model_configs=config,
                expansion_topk=int(config.get("max_top_k", 50)),
                device=-1,
                use_filter=False,
                filter_path=None,
                keep_score=True,
            )
            self.planner._agent_sequence_cache = self._sequence_cache
        return self._sequence_cache[key]

    def _predict_with_structure_sequence(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        target = self._target(payload)
        top_k = max(1, int(payload.get("top_k", 20)))
        predictor = self._configure_structure_sequence_predictor(payload)
        result = predictor.predict_precursors(target, topk=top_k)
        return {
            "ok": bool(result.get("reactants")),
            "target_smiles": target,
            "candidate_count": len(result.get("reactants") or ()),
            "result": result,
            "predictor": predictor.info(),
        }

    def _validate_candidates(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        target = self._target(payload)
        candidates = payload.get("candidates")
        if candidates is None:
            candidates = [payload.get("reactants")]
        elif isinstance(candidates, str):
            candidates = [candidates]
        validator = PrecursorCandidateValidator(model=None, mode="basic")
        rows = []
        for value in candidates:
            reactants = (
                value.get("reactants") if isinstance(value, Mapping) else value
            )
            if reactants is None:
                continue
            rows.append({
                "reactants": str(reactants),
                **validator.validate_precursors(target, str(reactants)),
            })
        return {
            "ok": True,
            "target_smiles": target,
            "valid_count": sum(row["valid"] for row in rows),
            "candidate_count": len(rows),
            "candidates": rows,
            "note": (
                "basic mode performs molecular sanity checks; it is not a "
                "trained forward reaction model"
            ),
        }

    def _check_stock_membership(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        value = self._target(payload)
        canonical = canonicalize_smiles(value)
        handle = getattr(self.planner, "plan_handle", None)
        if handle is None or not hasattr(handle, "starting_mols"):
            raise RuntimeError("call RetrosynthesisPlanner.initialize_search() before stock lookup")
        in_stock = canonical in handle.starting_mols
        return {
            "ok": True,
            "smiles": value,
            "canonical_smiles": canonical,
            "in_stock": bool(in_stock),
            "zero_step_solution": bool(in_stock),
            "stock_names": list(
                getattr(self.planner, "selected_stock_names", ())),
            "match_mode": "exact canonical SMILES",
        }

    def _estimate_search_cost(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        value = self._target(payload)
        handle = getattr(self.planner, "plan_handle", None)
        if handle is None or not hasattr(handle, "value_fn"):
            raise RuntimeError("call RetrosynthesisPlanner.initialize_search() before value evaluation")
        return {
            "ok": True,
            "smiles": value,
            "canonical_smiles": canonicalize_smiles(value),
            "value": float(handle.value_fn(value)),
            "value_mode": getattr(self.planner, "value_mode", None),
        }

    def _fuse_predictions(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        target = self._target(payload)
        predictors = payload.get("predictors") or ["graph_template", "structure_sequence"]
        overrides = {
            "database_enabled": bool(payload.get("use_database", False)),
            "memory_enabled": False,
            "local_repair_enabled": False,
            "candidate_fusion_enabled": True,
            "candidate_fusion_beam_width": int(payload.get("beam_width", 50)),
            "candidate_fusion_method": payload.get("fusion_method", "noisy_or"),
            "candidate_fusion_top1_safe": bool(
                payload.get("top1_safe", True)),
            "candidate_fusion_anchor_model": payload.get("anchor_model"),
            "candidate_fusion_top1_tie_epsilon": float(
                payload.get("top1_tie_epsilon", 1.0e-6)),
            "candidate_validation_mode": str(
                payload.get("validation_mode", "basic")),
        }
        resolved = resolve_search_profile("balanced", overrides)
        planner = self._get_profile_planner(resolved, predictors=predictors)
        generator = planner.plan_handle.enhancement_controller.one_step
        top_k = max(1, int(payload.get("top_k", 20)))
        result = generator.run(target, topk=top_k)
        return {
            "ok": bool(result and result.get("reactants")),
            "target_smiles": target,
            "profile": resolved,
            "predictors": self._selected_predictors(planner),
            "candidate_count": len((result or {}).get("reactants") or ()),
            "result": dict(result or {}),
        }

    def _resolve_profile_request(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        action = str(payload.get("action") or "list").lower()
        if action == "list":
            return {"ok": True, "profiles": deepcopy(SEARCH_PROFILES)}
        if action == "resolve":
            return {
                "ok": True,
                "profile": resolve_search_profile(
                    payload.get("profile"), payload.get("overrides")),
                "predictors": self._normalize_predictors(
                    payload.get("predictors")),
            }
        if action == "run":
            request = dict(payload)
            request.pop("action", None)
            request.setdefault("profile", "balanced")
            return self._plan_route(request)
        raise ValueError("action must be list, resolve, or run")

    def _query_search_history(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        memory = self._search_session().memory
        if memory is None:
            return {"ok": False, "error": "memory is disabled"}
        action = str(payload.get("action") or "stats").lower()
        if action == "stats":
            return {"ok": True, "memory": memory.history_statistics()}
        if action == "recall":
            target = str(payload.get("target_smiles") or payload.get("target") or "").strip()
            if not target:
                raise ValueError("target_smiles is required for recall")
            return {"ok": True, "memory": memory.recall_target_history(target, int(payload.get("limit", 10)))}
        raise ValueError("action must be stats or recall")

    def _lookup_catalog_precursors(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        target = str(
            payload.get("target_smiles") or payload.get("target") or ""
        ).strip()
        if not target:
            raise ValueError("target_smiles is required")
        generator = self._search_session().one_step
        query = getattr(generator, "query_reaction_catalog", None)
        if not callable(query):
            return {"ok": False, "error": "local database is disabled"}
        result = query(target, int(payload.get("top_k", 20)))
        return {"ok": True, **result}

    def _calculate_repair_width(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        controller = self._search_session()
        policy = controller.repair_policy
        if any(key in payload for key in ("base_top_k", "max_top_k", "rank_scale", "retry_growth", "min_increment")):
            policy = AdaptiveExpansionWidthPolicy(
                base_top_k=int(payload.get("base_top_k", policy.base_top_k)),
                max_top_k=int(payload.get("max_top_k", policy.max_top_k)),
                rank_scale=float(payload.get("rank_scale", policy.rank_scale)),
                retry_growth=float(payload.get("retry_growth", policy.retry_growth)),
                min_increment=int(payload.get("min_increment", policy.min_increment)),
            )
        decision = policy.decide(
            current_top_k=int(payload.get("current_top_k", policy.base_top_k)),
            parent_rank=payload.get("parent_rank"),
            parent_top_k=payload.get("parent_top_k"),
            repair_attempt=int(payload.get("repair_attempt", 0)),
            root=bool(payload.get("root", False)),
        )
        return {
            "ok": True,
            "decision": decision.to_dict(),
            "formula": "min(Kmax,max(Kcurrent+delta,ceil(K0*(1+lambda*q)*gamma^attempt)))",
        }


__all__ = ["AgentTool", "PlanningToolRegistry"]
