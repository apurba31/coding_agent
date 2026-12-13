import pytest

from coding_agent.planner import PlanRoute, SimplePlanner
from coding_agent.tools import RepositoryToolbox
from coding_agent.tools import host


@pytest.mark.parametrize(
    "system,label,shell",
    [
        ("Windows", "Windows", "cmd.exe"),
        ("Linux", "Linux", "/bin/sh"),
        ("Darwin", "macOS", "/bin/sh"),
    ],
)
def test_host(monkeypatch, system, label, shell):
    monkeypatch.setattr(host.platform, "system", lambda: system)
    report = host.system_info()
    assert f"OS: {label}" in report
    assert f"shell: {shell}" in report


def test_commands(monkeypatch):
    monkeypatch.setattr(host.shutil, "which", {"git": "/private/git"}.get)
    assert host.check_commands("git pwsh") == "git: found\npwsh: not found"
    for invalid in ("", "../bin/python", r"C:\git", "git --version", "git " * 21):
        with pytest.raises(ValueError):
            host.check_commands(invalid)


def test_find_files(tmp_path):
    tools = RepositoryToolbox(tmp_path)
    for path in ["a.py", "src/b.py", "src/c.PY", ".git/d.py", ".env", "src/token.key"]:
        target = tmp_path / path
        target.parent.mkdir(exist_ok=True)
        target.touch()
    assert tools.find_files("*.py") == "a.py\nsrc/b.py"
    assert tools.find_files("*") == "a.py\nsrc/b.py\nsrc/c.PY"
    assert "omitted" in tools.find_files("*", 1)
    with pytest.raises(ValueError):
        tools.find_files("../*")


def test_read_lines(tmp_path):
    tools = RepositoryToolbox(tmp_path)
    (tmp_path / "sample").write_bytes(b"one\r\ntwo  \nthree")
    assert tools.read_lines("sample", 2, 3) == "2: two  \n3: three"
    assert "past end" in tools.read_lines("sample", 4, 5)
    with pytest.raises(PermissionError):
        tools.read_lines(".env", 1, 2)
    for args in [("../sample", 1, 2), ("sample", 0, 2), ("sample", 1, 201)]:
        with pytest.raises(ValueError):
            tools.read_lines(*args)


@pytest.mark.parametrize(
    "goal",
    [
        "What operating system are we on?",
        "Is python3 installed?",
        "Find files matching *.toml",
        "Read lines 2 through 7 of README.md",
    ],
)
def test_portable_routes(goal):
    assert SimplePlanner().plan(goal).route == PlanRoute.TOOL
