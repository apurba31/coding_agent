import json
from datetime import UTC, datetime, timedelta

from typer.testing import CliRunner

from coding_agent import app as app_module
from coding_agent.automation import LocalAutomationStore


class FakeRunner:
    def __init__(self):
        self.prompts = []
        self.closed = False

    def execute(self, prompt, conversation_id=None):
        self.prompts.append(prompt)
        return {
            "status": "SUCCESS",
            "messages": [{"role": "assistant", "content": f"handled: {prompt}"}],
        }

    def close(self):
        self.closed = True


def test_eval_run_invokes_agent_and_scores_cases(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    cases = tmp_path / "cases.jsonl"
    cases.write_text(
        json.dumps({"prompt": "Find tests", "expected_contains": ["handled"]}) + "\n",
        encoding="utf-8",
    )
    fake = FakeRunner()
    monkeypatch.setattr(app_module, "_make_local_agent", lambda *args, **kwargs: fake)
    result = CliRunner().invoke(
        app_module.app,
        ["eval", str(cases), "--run", "--repo", str(repo)],
    )

    assert result.exit_code == 0, result.output
    assert "Agent passed 1/1" in result.output
    assert fake.prompts == ["Find tests"]
    assert fake.closed


def test_replay_rerun_calls_agent_for_saved_user_turns(tmp_path, monkeypatch):
    memory = tmp_path / "conversations"
    memory.mkdir()
    (memory / "turns.json").write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "user", "content": "What is here?"},
                    {"role": "assistant", "content": "old response"},
                ]
            }
        ),
        encoding="utf-8",
    )
    repo = tmp_path / "repo"
    repo.mkdir()
    fake = FakeRunner()
    monkeypatch.setattr(app_module, "_make_local_agent", lambda *args, **kwargs: fake)
    result = CliRunner().invoke(
        app_module.app,
        ["replay", "turns", "--memory-path", str(memory), "--rerun", "--repo", str(repo)],
    )

    assert result.exit_code == 0, result.output
    assert "Saved: old response" in result.output
    assert "Replayed: handled: What is here?" in result.output
    assert fake.prompts == ["What is here?"]
    assert fake.closed


def test_automation_execute_runs_due_job_and_marks_it_consumed(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    store = LocalAutomationStore(repo / ".mini-agent" / "automation.json")
    job = store.add(repo, "inspect recent changes", datetime.now(UTC) - timedelta(seconds=1))
    fake = FakeRunner()
    monkeypatch.setattr(app_module, "_make_local_agent", lambda *args, **kwargs: fake)
    result = CliRunner().invoke(
        app_module.app,
        ["automation", "run-due", "--repo", str(repo), "--execute"],
    )

    assert result.exit_code == 0, result.output
    assert f"Job {job.job_id}: SUCCESS" in result.output
    assert fake.prompts == ["inspect recent changes"]
    assert store.due() == []
    assert fake.closed
