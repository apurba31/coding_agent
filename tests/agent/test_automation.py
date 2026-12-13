from datetime import UTC, datetime, timedelta

import pytest

from coding_agent.automation import LocalAutomationStore


def test_due_time_job_is_one_shot(tmp_path):
    store = LocalAutomationStore(tmp_path / "jobs.json")
    job = store.add(tmp_path, "run test suite", datetime.now(UTC) - timedelta(seconds=1))

    assert [item.job_id for item in store.due()] == [job.job_id]
    store.mark_run(job.job_id)
    assert store.due() == []


def test_event_job_is_repository_confined_and_detects_change(tmp_path):
    watched = tmp_path / "status.txt"
    watched.write_text("before", encoding="utf-8")
    store = LocalAutomationStore(tmp_path / ".mini-agent" / "jobs.json")
    job = store.add(tmp_path, "inspect changed file", datetime.now(UTC), "status.txt")
    assert store.due() == []
    watched.write_text("after", encoding="utf-8")
    assert store.due()[0].job_id == job.job_id
    store.mark_run(job.job_id)
    assert store.due() == []
    with pytest.raises(ValueError, match="outside the repository"):
        store.add(tmp_path, "unsafe", datetime.now(UTC), "../outside")
    with pytest.raises(PermissionError, match="secret"):
        store.add(tmp_path, "unsafe", datetime.now(UTC), ".env")


def test_scheduled_job_requires_timezone(tmp_path):
    with pytest.raises(ValueError, match="timezone"):
        LocalAutomationStore(tmp_path / "jobs.json").add(tmp_path, "task", datetime(2026, 1, 1))
