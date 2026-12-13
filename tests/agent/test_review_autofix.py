import subprocess
from types import SimpleNamespace

import pytest

from coding_agent.review_autofix import propose_and_apply_fix


class FakeClient:
    def __init__(self, content):
        self.content = content

    def generate_response(self, **kwargs):
        message = SimpleNamespace(content=self.content)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def _git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


def test_autofix_applies_only_a_git_validated_patch(tmp_path):
    _git(tmp_path, "init")
    _git(tmp_path, "config", "user.email", "test@example.invalid")
    _git(tmp_path, "config", "user.name", "Test")
    file = tmp_path / "code.py"
    file.write_text("result = 1\n", encoding="utf-8")
    _git(tmp_path, "add", "code.py")
    _git(tmp_path, "commit", "-m", "initial")
    patch = (
        "diff --git a/code.py b/code.py\n"
        "index 92d5f1f..5f1a2a0 100644\n"
        "--- a/code.py\n+++ b/code.py\n@@ -1 +1 @@\n-result = 1\n+result = 2\n"
    )

    result = propose_and_apply_fix(FakeClient(patch), tmp_path, "diff")

    assert "Applied patch" in result
    assert file.read_text(encoding="utf-8") == "result = 2\n"


def test_autofix_rejects_parent_path(tmp_path):
    patch = (
        "diff --git a/../outside b/../outside\n--- a/../outside\n"
        "+++ b/../outside\n@@ -1 +1 @@\n-a\n+b\n"
    )
    with pytest.raises(ValueError, match="disallowed path"):
        propose_and_apply_fix(FakeClient(patch), tmp_path, "diff")


def test_autofix_rejects_git_metadata_paths(tmp_path):
    patch = (
        "diff --git a/.git/config b/.git/config\n--- a/.git/config\n"
        "+++ b/.git/config\n@@ -1 +1 @@\n-a\n+b\n"
    )
    with pytest.raises(ValueError, match="protected local-state"):
        propose_and_apply_fix(FakeClient(patch), tmp_path, "diff")
