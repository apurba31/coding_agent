import subprocess

import pytest

from coding_agent.tools.git import GitToolbox


def _git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


def test_managed_worktree_create_list_remove(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "config", "user.name", "Test")
    (repo / "README.md").write_text("test\n")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-m", "initial")
    tools = GitToolbox(repo)

    path, branch = tools.create_worktree("feature-one")
    assert path.exists()
    assert branch in tools.list_worktrees()
    assert tools.remove_worktree("feature-one") == path
    assert not path.exists()


def test_worktree_name_blocks_paths(tmp_path):
    with pytest.raises(ValueError):
        GitToolbox(tmp_path).create_worktree("../outside")
