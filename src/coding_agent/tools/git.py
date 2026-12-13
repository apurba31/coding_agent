"""Read-only Git inspection via GitPython (no shelling out).

Git is optional: ordinary directory scanning does not require a repository.
These tools provide repository history and working-tree information without
invoking `git` as a free-form shell command.
"""

from __future__ import annotations

import re
import uuid
from pathlib import Path

from git import InvalidGitRepositoryError, Repo
from git.exc import GitError

_SECRET_DIFF_PATHS = (
    ":(exclude,glob)**/.env",
    ":(exclude,glob)**/.env.*",
    ":(exclude,glob)**/credentials.json",
    ":(exclude,glob)**/secrets.json",
    ":(exclude,glob)**/id_rsa",
    ":(exclude,glob)**/id_dsa",
    ":(exclude,glob)**/id_ecdsa",
    ":(exclude,glob)**/id_ed25519",
    ":(exclude,glob)**/*.pem",
    ":(exclude,glob)**/*.key",
    ":(exclude,glob)**/*.p12",
    ":(exclude,glob)**/*.pfx",
    ":(exclude,glob)**/*.keystore",
)


class GitToolbox:
    """Expose read-only Git operations constrained to a working tree."""

    def __init__(self, repo_root: str | Path) -> None:
        self.root = Path(repo_root).resolve()

    def _repo(self) -> Repo:
        try:
            repo = Repo(self.root, search_parent_directories=True)
        except InvalidGitRepositoryError as error:
            raise ValueError(f"Not a Git repository: {self.root}") from error
        working_tree = Path(repo.working_tree_dir or self.root).resolve()
        try:
            self.root.relative_to(working_tree)
        except ValueError as error:
            raise ValueError("Requested path is outside the Git working tree") from error
        return repo

    def status(self) -> str:
        """Return porcelain-ish status text for the working tree."""
        try:
            return self._repo().git.status()
        except GitError as error:
            raise RuntimeError(f"git status failed: {error}") from error

    def diff(self, base: str | None = None) -> str:
        """Return working changes, optionally compared with a commit or branch."""
        try:
            repo = self._repo()
            if base is not None:
                base_commit = repo.commit(base)
                return repo.git.diff(base_commit.hexsha, "--", ".", *_SECRET_DIFF_PATHS)
            unstaged = repo.git.diff("--", ".", *_SECRET_DIFF_PATHS)
            staged = repo.git.diff("--cached", "--", ".", *_SECRET_DIFF_PATHS)
            parts = [part for part in (unstaged, staged) if part]
            return "\n\n".join(parts)
        except GitError as error:
            raise RuntimeError(f"git diff failed: {error}") from error

    def log(self, max_count: int = 10) -> str:
        """Return a bounded list of recent commit summaries."""
        if not 1 <= max_count <= 50:
            raise ValueError("max_count must be between 1 and 50")
        try:
            commits = self._repo().iter_commits(max_count=max_count)
            return "\n".join(f"{commit.hexsha[:8]} {commit.summary}" for commit in commits)
        except GitError as error:
            raise RuntimeError(f"git log failed: {error}") from error

    def branches(self) -> str:
        """Return local branch names and mark the current branch."""
        repo = self._repo()
        try:
            active_branch = repo.active_branch.name
        except TypeError:
            active_branch = None
        return "\n".join(
            f"{'* ' if branch.name == active_branch else '  '}{branch.name}"
            for branch in sorted(repo.branches, key=lambda branch: branch.name.casefold())
        )

    def changed_files(self) -> list[str]:
        """Working-tree paths that differ from HEAD, plus untracked files."""
        repo = self._repo()
        changed = {item.a_path for item in repo.index.diff(None) if item.a_path}
        changed.update(item.a_path for item in repo.index.diff("HEAD") if item.a_path)
        changed.update(repo.untracked_files)
        return sorted(path for path in changed if path)

    def worktree_root(self) -> Path:
        """Return the sibling directory reserved for Mini Agent worktrees."""
        return self.root.parent / f"{self.root.name}.mini-agent-worktrees"

    @staticmethod
    def _worktree_name(name: str) -> str:
        if "/" in name or "\\" in name:
            raise ValueError("Worktree name must not contain path separators")
        slug = re.sub(r"[^A-Za-z0-9._-]+", "-", name.strip()).strip(".-_")
        if not slug or slug in {".", ".."} or len(slug) > 64:
            raise ValueError("Worktree name must contain 1-64 letters, digits, dots, or dashes")
        return slug

    def _managed_worktree_path(self, slug: str) -> Path:
        managed_root = self.worktree_root()
        if managed_root.is_symlink():
            raise ValueError(f"Managed worktree root cannot be a symlink: {managed_root}")
        resolved_root = managed_root.resolve()
        if resolved_root.parent != self.root.parent.resolve():
            raise ValueError("Managed worktree root must remain beside the repository")
        return resolved_root / slug

    def create_worktree(self, name: str, base: str = "HEAD") -> tuple[Path, str]:
        """Create an isolated branch checkout outside the main working tree."""
        repo = self._repo()
        slug = self._worktree_name(name)
        destination = self._managed_worktree_path(slug)
        if destination.exists():
            raise FileExistsError(f"Worktree path already exists: {destination}")
        base_commit = repo.commit(base)
        branch = f"mini-agent/{slug}-{uuid.uuid4().hex[:8]}"
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            repo.git.worktree("add", "-b", branch, str(destination), base_commit.hexsha)
        except GitError as error:
            raise RuntimeError(f"Unable to create worktree: {error}") from error
        return destination, branch

    def list_worktrees(self) -> str:
        """Return Git's worktree inventory in a readable form."""
        try:
            return self._repo().git.worktree("list")
        except GitError as error:
            raise RuntimeError(f"Unable to list worktrees: {error}") from error

    def remove_worktree(self, name: str) -> Path:
        """Remove one managed worktree; Git refuses dirty worktrees by default."""
        slug = self._worktree_name(name)
        destination = self._managed_worktree_path(slug)
        if not destination.exists():
            raise FileNotFoundError(f"Managed worktree not found: {destination}")
        try:
            self._repo().git.worktree("remove", str(destination))
        except GitError as error:
            raise RuntimeError(f"Unable to remove worktree: {error}") from error
        return destination
