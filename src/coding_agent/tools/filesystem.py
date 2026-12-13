"""Repository-scoped filesystem tools for read/write operations."""

from __future__ import annotations

from fnmatch import fnmatchcase
from itertools import islice
from pathlib import Path

from coding_agent.scanner.ignore import IGNORE_DIRECTORIES
from coding_agent.security import SecurityPolicy


class RepositoryToolbox:
    """Restrict file operations to a specific repository root."""

    def __init__(self, repo_root: str | Path, policy: SecurityPolicy | None = None):
        self.policy = policy or SecurityPolicy(repo_root)
        self.root = self.policy.root

    def _resolve_path(self, relative_or_absolute: str | Path) -> Path:
        return self.policy.resolve_inside_repo(relative_or_absolute)

    def read_file(self, path: str | Path) -> str:
        target = self.policy.allow_read(path)
        if not target.is_file():
            raise FileNotFoundError(f"Not a file: {path}")
        return target.read_text(encoding="utf-8", errors="replace")

    def write_file(self, path: str | Path, content: str) -> str:
        target = self.policy.allow_write(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return str(target.relative_to(self.root))

    def list_dir(self, path: str | Path = ".") -> list[str]:
        target = self._resolve_path(path)
        if not target.exists():
            raise FileNotFoundError(f"Directory not found: {path}")
        if not target.is_dir():
            raise NotADirectoryError(f"Not a directory: {path}")
        names: list[str] = []
        for child in sorted(target.iterdir(), key=lambda item: item.name):
            if self.policy.is_secret_path(child):
                continue
            names.append(child.name)
        return names

    def read_lines(self, path: str, start: int, end: int) -> str:
        """Read an inclusive, one-based range with line numbers."""
        if not 1 <= start <= end <= start + 199:
            raise ValueError("Use positive, ordered line numbers spanning at most 200 lines.")
        target = self.policy.allow_read(path)
        if not target.is_file():
            raise FileNotFoundError(f"Not a file: {path}")
        lines = []
        with target.open(encoding="utf-8", errors="replace") as source:
            for number, line in enumerate(islice(source, start - 1, end), start):
                lines.append(f"{number}: {line}".rstrip("\n"))
        return self.policy.clip_output("\n".join(lines) or "(past end of file)")

    def find_files(self, pattern: str, limit: int = 50) -> str:
        """Match basenames recursively with identical case rules on every host."""
        if not pattern or "/" in pattern or "\\" in pattern or not 1 <= limit <= 200:
            raise ValueError("Use a filename glob without directories and a limit of 1-200.")
        matches = []
        for directory, dirs, files in self.root.walk():
            dirs[:] = sorted(
                name
                for name in dirs
                if name.casefold() not in IGNORE_DIRECTORIES
                and not self.policy.is_secret_path(name)
                and not (directory / name).is_junction()
            )
            for name in sorted(files):
                if not fnmatchcase(name, pattern) or self.policy.is_secret_path(name):
                    continue
                child = directory / name
                if child.is_symlink() or not child.is_file():
                    continue
                if len(matches) == limit:
                    matches.append("...[more matches omitted]")
                    return self.policy.clip_output("\n".join(matches))
                matches.append(child.relative_to(self.root).as_posix())
        return self.policy.clip_output("\n".join(matches) or "(no matches)")
