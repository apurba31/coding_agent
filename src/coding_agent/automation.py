"""Local due-time and filesystem-event jobs; never contacts a scheduler service."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from coding_agent.security import SecurityPolicy


class LocalJob(BaseModel):
    model_config = ConfigDict(extra="forbid")
    job_id: str = Field(pattern=r"^[a-f0-9]{12}$")
    repository: str
    prompt: str = Field(min_length=1, max_length=4_000)
    due_at: datetime
    event_path: str | None = None
    event_hash: str | None = None
    enabled: bool = True


class LocalAutomationStore:
    """Store inspectable local jobs in a JSON file."""

    def __init__(self, path: str | Path = ".mini-agent/automation.json") -> None:
        self.path = Path(path).resolve()

    def list(self) -> list[LocalJob]:
        if not self.path.exists():
            return []
        try:
            return [
                LocalJob.model_validate(item) for item in json.loads(self.path.read_text("utf-8"))
            ]
        except (OSError, ValueError) as error:
            raise ValueError(f"Unable to read local automation jobs: {error}") from error

    def add(
        self, repository: str | Path, prompt: str, due_at: datetime, event_path: str | None = None
    ) -> LocalJob:
        if due_at.tzinfo is None:
            raise ValueError("due_at must include a timezone")
        event_hash = None
        if event_path:
            root = Path(repository).resolve()
            path = SecurityPolicy(root).allow_read(event_path)
            event_hash = self._hash(path)
            event_path = path.relative_to(root).as_posix()
        job = LocalJob(
            job_id=uuid4().hex[:12],
            repository=str(Path(repository).resolve()),
            prompt=prompt,
            due_at=due_at,
            event_path=event_path,
            event_hash=event_hash,
        )
        jobs = self.list()
        jobs.append(job)
        self._save(jobs)
        return job

    def due(self, now: datetime | None = None) -> list[LocalJob]:
        now = now or datetime.now(UTC)
        ready = []
        for job in self.list():
            if not job.enabled:
                continue
            if job.event_path:
                path = SecurityPolicy(job.repository).allow_read(job.event_path)
                changed = self._hash(path) != job.event_hash
                if changed:
                    ready.append(job)
            elif job.due_at <= now:
                ready.append(job)
        return ready

    def mark_run(self, job_id: str) -> LocalJob:
        jobs = self.list()
        for job in jobs:
            if job.job_id == job_id:
                if job.event_path:
                    path = SecurityPolicy(job.repository).allow_read(job.event_path)
                    job.event_hash = self._hash(path)
                else:
                    job.enabled = False
                self._save(jobs)
                return job
        raise ValueError("Unknown automation job")

    @staticmethod
    def _hash(path: Path) -> str:
        import hashlib

        try:
            return hashlib.sha256(path.read_bytes()).hexdigest()
        except FileNotFoundError:
            return "missing"

    def _save(self, jobs: list[LocalJob]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps([job.model_dump(mode="json") for job in jobs], indent=2) + "\n", "utf-8"
        )
        temporary.replace(self.path)
