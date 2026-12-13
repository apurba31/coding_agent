"""Small JSON-backed store for resumable coding goals."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

GoalStatus = Literal["active", "paused", "completed", "abandoned"]
_VALID_STATUSES = {"active", "paused", "completed", "abandoned"}
_GOAL_ID = re.compile(r"^[a-f0-9]{12}$")


def _now() -> datetime:
    return datetime.now(UTC)


class GoalUpdate(BaseModel):
    """One recorded interaction associated with a goal."""

    model_config = ConfigDict(extra="forbid")

    created_at: datetime = Field(default_factory=_now)
    request: str = Field(min_length=1, max_length=4_000)
    response: str = Field(default="", max_length=12_000)
    agent_status: str = Field(default="SUCCESS", max_length=32)


class GoalRecord(BaseModel):
    """Objective, acceptance criteria, and durable progress for one coding task."""

    model_config = ConfigDict(extra="forbid")

    goal_id: str = Field(pattern=r"^[a-f0-9]{12}$")
    repository_root: str = Field(min_length=1, max_length=4_000)
    objective: str = Field(min_length=1, max_length=4_000)
    acceptance_criteria: list[str] = Field(default_factory=list, max_length=30)
    status: GoalStatus = "active"
    conversation_id: str | None = None
    created_at: datetime = Field(default_factory=_now)
    updated_at: datetime = Field(default_factory=_now)
    updates: list[GoalUpdate] = Field(default_factory=list, max_length=500)


class GoalStore:
    """Persist goals as individual JSON files so they are easy to inspect and copy."""

    def __init__(self, storage_path: str | Path = ".mini-agent/goals") -> None:
        self.storage_path = Path(storage_path).resolve()

    def create(
        self,
        repository_root: str | Path,
        objective: str,
        acceptance_criteria: list[str] | None = None,
    ) -> GoalRecord:
        record = GoalRecord(
            goal_id=uuid4().hex[:12],
            repository_root=str(Path(repository_root).resolve()),
            objective=objective.strip(),
            acceptance_criteria=[
                item.strip() for item in acceptance_criteria or [] if item.strip()
            ],
        )
        self.save(record)
        return record

    def get(self, goal_id: str) -> GoalRecord:
        path = self._path(goal_id)
        try:
            return GoalRecord.model_validate_json(path.read_text(encoding="utf-8"))
        except FileNotFoundError as error:
            raise FileNotFoundError(f"Goal not found: {goal_id}") from error
        except (OSError, ValueError) as error:
            raise ValueError(f"Unable to read goal {goal_id}: {error}") from error

    def list(self) -> list[GoalRecord]:
        self.storage_path.mkdir(parents=True, exist_ok=True)
        records: list[GoalRecord] = []
        for path in sorted(self.storage_path.glob("*.json")):
            records.append(GoalRecord.model_validate_json(path.read_text(encoding="utf-8")))
        return sorted(records, key=lambda item: item.updated_at, reverse=True)

    def save(self, record: GoalRecord) -> None:
        if record.status not in _VALID_STATUSES:
            raise ValueError(f"Unknown goal status: {record.status}")
        record.updated_at = _now()
        self.storage_path.mkdir(parents=True, exist_ok=True)
        path = self._path(record.goal_id)
        temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        try:
            temporary.write_text(record.model_dump_json(indent=2) + "\n", encoding="utf-8")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    def set_status(self, goal_id: str, status: GoalStatus) -> GoalRecord:
        if status not in _VALID_STATUSES:
            raise ValueError(f"Status must be one of: {', '.join(sorted(_VALID_STATUSES))}")
        record = self.get(goal_id)
        record.status = status
        self.save(record)
        return record

    def link_conversation(self, goal_id: str, conversation_id: str) -> GoalRecord:
        record = self.get(goal_id)
        record.conversation_id = conversation_id
        self.save(record)
        return record

    def add_update(
        self,
        goal_id: str,
        request: str,
        response: str,
        agent_status: str,
    ) -> GoalRecord:
        record = self.get(goal_id)
        record.updates.append(
            GoalUpdate(
                request=request[:4_000],
                response=response[:12_000],
                agent_status=agent_status,
            )
        )
        if len(record.updates) > 500:
            record.updates = record.updates[-500:]
        self.save(record)
        return record

    @staticmethod
    def context(record: GoalRecord) -> str:
        criteria = (
            "\n".join(f"- {item}" for item in record.acceptance_criteria) or "- None supplied"
        )
        updates = (
            "\n".join(
                f"- {item.created_at.isoformat()}: {item.request} [{item.agent_status}]"
                + (f" — {item.response}" if item.response else "")
                for item in record.updates[-10:]
            )
            or "- No recorded progress yet"
        )
        return (
            f"Active persisted goal ({record.goal_id}):\n{record.objective}\n\n"
            f"Acceptance criteria:\n{criteria}\n\nRecent progress:\n{updates}\n\n"
            "Work toward the objective across turns. Report evidence for completed criteria. "
            "Do not mark the goal complete yourself; the user controls its status."
        )

    def _path(self, goal_id: str) -> Path:
        if not _GOAL_ID.fullmatch(goal_id):
            raise ValueError("Goal ID must be the 12-character ID returned by goal create")
        return self.storage_path / f"{goal_id}.json"
