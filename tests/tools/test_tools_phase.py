"""Tests for the tool subsystem phase."""

from types import SimpleNamespace

import pytest

from coding_agent.tools.filesystem import RepositoryToolbox
from coding_agent.tools.git import GitToolbox
from coding_agent.tools.terminal import TerminalTool


def test_repository_toolbox_restricts_paths_to_repository(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "src").mkdir()
    (repo / "src" / "alpha.py").write_text("print('safe')\n", encoding="utf-8")

    toolbox = RepositoryToolbox(repo)

    assert toolbox.read_file("src/alpha.py") == "print('safe')\n"
    with pytest.raises(ValueError, match="outside the repository"):
        toolbox.read_file("../outside.py")


def test_repository_toolbox_writes_within_repo_only(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    toolbox = RepositoryToolbox(repo)

    toolbox.write_file("notes.txt", "hello\n")
    assert (repo / "notes.txt").read_text(encoding="utf-8") == "hello\n"

    with pytest.raises(ValueError, match="outside the repository"):
        toolbox.write_file("../escape.txt", "nope")


def test_run_tests_tool_is_registered_with_terminal_enabled(tmp_path):
    from coding_agent.app import create_coding_tools

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "tests").mkdir()
    (repo / "tests" / "sample_test.py").write_text(
        "def test_ok():\n    assert True\n",
        encoding="utf-8",
    )

    class EmptyRetriever:
        def search(self, query, top_k):
            return []

    registry = create_coding_tools(
        repo,
        EmptyRetriever(),
        allow_terminal=True,
    )
    assert registry.has_tool("run_tests")
    from coding_agent.tools.models import ToolCall

    outcome = registry.call(ToolCall("run_tests", {"target": "tests"}))
    assert outcome.success
    assert "exit_code=" in str(outcome.result)


def test_terminal_tool_blocks_dangerous_shell_metacharacters(tmp_path):
    tool = TerminalTool(cwd=tmp_path)

    result = tool.run("echo hello")
    assert result["success"] is True
    assert "hello" in result["stdout"]

    blocked = tool.run("echo hello; rm -rf /")
    assert blocked["success"] is False
    assert "unsafe" in blocked["error"].lower()


def test_terminal_tool_runs_power_shell_without_shell_interpolation(tmp_path, monkeypatch):
    import coding_agent.tools.terminal as terminal_module

    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0, stdout="hello\n", stderr="")

    monkeypatch.setattr(terminal_module, "which", lambda name: "C:\\Tools\\pwsh.exe")
    monkeypatch.setattr(terminal_module.subprocess, "run", fake_run)

    result = TerminalTool(cwd=tmp_path).run_powershell("Write-Output hello")

    assert result["success"] is True
    assert result["stdout"] == "hello\n"
    assert calls == [
        (
            [
                "C:\\Tools\\pwsh.exe",
                "-NoLogo",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "Write-Output hello",
            ],
            {
                "shell": False,
                "cwd": str(tmp_path.resolve()),
                "capture_output": True,
                "text": True,
                "check": False,
                "timeout": 15.0,
            },
        )
    ]


def test_terminal_tool_reports_missing_powershell(tmp_path, monkeypatch):
    import coding_agent.tools.terminal as terminal_module

    monkeypatch.setattr(terminal_module, "which", lambda name: None)
    result = TerminalTool(cwd=tmp_path).run_powershell("Get-Location")

    assert not result["success"]
    assert "PowerShell was not found" in result["error"]


def test_git_toolbox_reports_recent_commits_and_branches(tmp_path):
    from git import Repo

    repo = Repo.init(tmp_path)
    repo.config_writer().set_value("user", "name", "Test User").release()
    repo.config_writer().set_value("user", "email", "test@example.com").release()
    source = tmp_path / "README.md"
    source.write_text("first\n", encoding="utf-8")
    repo.index.add(["README.md"])
    first_commit = repo.index.commit("Initial fixture commit")
    repo.create_head("feature/docs")

    toolbox = GitToolbox(tmp_path)

    assert toolbox.log(max_count=1) == f"{first_commit.hexsha[:8]} Initial fixture commit"
    assert toolbox.branches().splitlines() == [
        f"  {branch.name}" if branch.name != repo.active_branch.name else f"* {branch.name}"
        for branch in sorted(repo.branches, key=lambda branch: branch.name.casefold())
    ]


def test_git_toolbox_bounds_log_results(tmp_path):
    with pytest.raises(ValueError, match="between 1 and 50"):
        GitToolbox(tmp_path).log(max_count=0)
