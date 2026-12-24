"""Read and write tool observations during an Agent run."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable, Mapping, Sequence, TypeVar

from .observation_store import ObservationKey, ToolObservationStore, ToolOutcome

AgentToolType = TypeVar("AgentToolType")
OBSERVATION_EXPERIENCE_TOOL_NAME = "summarize_tool_outcomes"


@dataclass(frozen=True)
class ToolExecutionEvent:
    evidence_id: str
    outcome: ToolOutcome


def build_observation_tools(
    memory: ToolObservationStore,
    *,
    task_id: str,
    tool_version: str,
    latest_event: Callable[[str], ToolExecutionEvent | None],
    tool_factory: Callable[
        [str, str, Callable[[Mapping[str, Any]], Mapping[str, Any]]], AgentToolType
    ],
) -> tuple[AgentToolType, AgentToolType]:
    """Bind tools to the current task and to its executor's observation stream."""
    def require_string(payload: Mapping[str, Any], name: str) -> str:
        value = payload.get(name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a nonempty string")
        return value

    def get_key(payload: Mapping[str, Any]) -> ObservationKey:
        return ObservationKey(task_id, tool_version, require_string(payload, "call_id"))

    def recall(payload: Mapping[str, Any]) -> dict[str, Any]:
        key = get_key(payload)
        history = memory.history(key)
        last = history[-1] if history else None
        usable = next(
            (item for item in reversed(history)
             if item.outcome in (ToolOutcome.COMPLETED, ToolOutcome.NO_RESULT)),
            None,
        )
        return {
            "revision": last.revision if last else 0,
            "last_observation": asdict(last) if last else None,
            "recall": asdict(usable) if usable else None,
        }

    def record(payload: Mapping[str, Any]) -> dict[str, Any]:
        key = get_key(payload)
        expected = payload.get("expected_revision")
        if type(expected) is not int or expected < 0:
            raise ValueError("expected_revision must be a nonnegative integer")
        evidence_id = require_string(payload, "evidence_id")
        event = latest_event(key.call_id)
        if event is None or event.evidence_id != evidence_id:
            raise ValueError("evidence ID is not the current executor event for this call")

        history = memory.history(key)
        if history and history[-1].evidence_id == evidence_id:
            return {"revision": history[-1].revision, "saved": False}
        revision = memory.record(
            key, event.outcome, evidence_id, expected_revision=expected
        )
        return {"revision": revision, "saved": True}

    return (
        tool_factory(
            "recall_tool_observation",
            "Read memory for call_id before deciding whether to reuse an observation.",
            recall,
        ),
        tool_factory(
            "record_tool_observation",
            "Add or revise memory using call_id, evidence_id, and expected_revision. "
            "Use 0 when no memory exists.",
            record,
        ),
    )


def build_observation_summary_tool(
    memory: ToolObservationStore,
    *,
    task_id: str,
    tool_version: str,
    history_task_ids: Sequence[str],
    tool_factory: Callable[
        [str, str, Callable[[Mapping[str, Any]], Mapping[str, Any]]], AgentToolType
    ],
) -> AgentToolType:
    """Summarize what followed the first operational failure in prior tasks."""
    if isinstance(history_task_ids, str) or any(
        not isinstance(old_task, str) or not old_task.strip()
        for old_task in history_task_ids
    ):
        raise ValueError("history_task_ids must be a sequence of nonempty task IDs")
    prior_tasks = tuple(
        old_task for old_task in dict.fromkeys(history_task_ids) if old_task != task_id
    )

    def summarize(payload: Mapping[str, Any]) -> dict[str, Any]:
        call_id = payload.get("call_id")
        if not isinstance(call_id, str) or not call_id.strip():
            raise ValueError("call_id must be a nonempty string")
        after = payload.get("after")
        if after not in (ToolOutcome.TIMEOUT.value, ToolOutcome.FAILED.value):
            raise ValueError("after must be timeout or failed")

        counts = {outcome.value: 0 for outcome in ToolOutcome}
        pending = 0
        for old_task in prior_tasks:
            history = memory.history(ObservationKey(old_task, tool_version, call_id))
            for index, observation in enumerate(history):
                if observation.outcome.value != after:
                    continue
                if index + 1 < len(history):
                    counts[history[index + 1].outcome.value] += 1
                else:
                    pending += 1
                break

        return {
            "after": after,
            "matched_tasks": sum(counts.values()) + pending,
            "next_observations": counts,
            "no_followup": pending,
        }

    return tool_factory(
        OBSERVATION_EXPERIENCE_TOOL_NAME,
        "Summarize what followed a timeout or failure in authorized prior tasks "
        "for the same call and tool version. Input: call_id and after.",
        summarize,
    )
