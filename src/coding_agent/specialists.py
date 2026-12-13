"""Repository-local specialist profiles stored as small Markdown files."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SpecialistProfile:
    name: str
    description: str
    instructions: str
    tools: tuple[str, ...] = ()


class SpecialistLibrary:
    """Load named specialist instructions without executing profile content."""

    def __init__(self, repo: str | Path) -> None:
        self.root = Path(repo).resolve() / ".agents" / "agents"

    def list(self) -> list[SpecialistProfile]:
        if not self.root.exists():
            return []
        return [self.load(path.stem) for path in sorted(self.root.glob("*.md"))]

    def load(self, name: str) -> SpecialistProfile:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
            raise ValueError("Invalid specialist name")
        path = (self.root / f"{name}.md").resolve()
        if not path.is_relative_to(self.root.resolve()):
            raise ValueError("Specialist path escapes its repository directory")
        text = path.read_text(encoding="utf-8")
        if len(text) > 20_000:
            raise ValueError("Specialist profile exceeds 20 KB")
        description, tools, instructions = "", (), text
        if text.startswith("---\n"):
            _, header, instructions = text.split("---\n", 2)
            for line in header.splitlines():
                key, separator, value = line.partition(":")
                if not separator:
                    continue
                if key.strip() == "description":
                    description = value.strip()
                elif key.strip() == "tools":
                    tools = tuple(item.strip() for item in value.split(",") if item.strip())
        return SpecialistProfile(name, description, instructions.strip(), tools)
