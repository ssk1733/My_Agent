"""Revisioned memory for tool outcomes and their evidence references."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
import sqlite3


class ToolOutcome(str, Enum):
    COMPLETED = "completed"
    NO_RESULT = "no_result"
    TIMEOUT = "timeout"
    FAILED = "failed"


@dataclass(frozen=True)
class ObservationKey:
    task_id: str
    tool_version: str
    call_id: str

    def __post_init__(self):
        if not all(field.strip() for field in self.values()):
            raise ValueError("task ID, tool version, and call ID must be nonempty")

    def values(self) -> tuple[str, str, str]:
        return self.task_id, self.tool_version, self.call_id


@dataclass(frozen=True)
class ToolObservation:
    revision: int
    outcome: ToolOutcome
    evidence_id: str
    recorded_at: str


class ObservationRevisionConflict(RuntimeError):
    """An intervening observation changed the current revision."""


class ToolObservationStore:
    """Store outcome metadata in a dedicated SQLite database."""

    def __init__(self, path: Path):
        self.path = Path(path)
        with closing(self._connect()) as connection, connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS tool_observations (
                    task_id TEXT NOT NULL,
                    tool_version TEXT NOT NULL,
                    call_id TEXT NOT NULL,
                    revision INTEGER NOT NULL,
                    outcome TEXT NOT NULL,
                    evidence_id TEXT NOT NULL,
                    recorded_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (task_id, tool_version, call_id, revision)
                )
                """
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=10.0)

    def record(
        self,
        key: ObservationKey,
        outcome: ToolOutcome,
        evidence_id: str,
        *,
        expected_revision: int,
    ) -> int:
        """Append a revision, or reject stale writers before inserting."""
        outcome = ToolOutcome(outcome)
        if not evidence_id.strip():
            raise ValueError("evidence ID must be nonempty")
        with closing(self._connect()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                """
                SELECT COALESCE(MAX(revision), 0)
                FROM tool_observations
                WHERE task_id = ? AND tool_version = ? AND call_id = ?
                """,
                key.values(),
            ).fetchone()
            current_revision = row[0]
            if current_revision != expected_revision:
                raise ObservationRevisionConflict(
                    f"expected revision {expected_revision}, found {current_revision}"
                )
            revision = current_revision + 1
            connection.execute(
                """
                INSERT INTO tool_observations
                    (task_id, tool_version, call_id, revision, outcome, evidence_id)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (*key.values(), revision, outcome.value, evidence_id),
            )
        return revision

    def history(self, key: ObservationKey) -> list[ToolObservation]:
        """Read all revisions, including failed calls and timeouts."""
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT revision, outcome, evidence_id, recorded_at
                FROM tool_observations
                WHERE task_id = ? AND tool_version = ? AND call_id = ?
                ORDER BY revision
                """,
                key.values(),
            ).fetchall()
        return [
            ToolObservation(revision, ToolOutcome(outcome), evidence_id, recorded_at)
            for revision, outcome, evidence_id, recorded_at in rows
        ]

    def recall(self, key: ObservationKey) -> ToolObservation | None:
        """Read the latest result-bearing observation for the exact call."""
        with closing(self._connect()) as connection:
            row = connection.execute(
                """
                SELECT revision, outcome, evidence_id, recorded_at
                FROM tool_observations
                WHERE task_id = ? AND tool_version = ? AND call_id = ?
                    AND outcome IN ('completed', 'no_result')
                ORDER BY revision DESC
                LIMIT 1
                """,
                key.values(),
            ).fetchone()
        if row is None:
            return None
        revision, outcome, evidence_id, recorded_at = row
        return ToolObservation(revision, ToolOutcome(outcome), evidence_id, recorded_at)
