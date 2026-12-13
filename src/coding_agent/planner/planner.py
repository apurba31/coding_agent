"""Small, deterministic planner for routing requests through the agent pipeline."""

import re
from abc import ABC, abstractmethod

from .models import PlanRoute, TaskPlan

_REPOSITORY_TERMS = {
    "bug",
    "class",
    "code",
    "file",
    "files",
    "definition",
    "function",
    "functions",
    "git",
    "history",
    "implementation",
    "implement",
    "memory",
    "method",
    "methods",
    "module",
    "project",
    "reference",
    "references",
    "repo",
    "repository",
    "source",
    "symbol",
    "symbols",
    "test",
    "tests",
    "branch",
    "branches",
    "commit",
    "commits",
    "diff",
    "status",
}
_TOOL_INTENTS = {
    "add",
    "append",
    "change",
    "create",
    "definition",
    "edit",
    "find",
    "locate",
    "modify",
    "remember",
    "recall",
    "open",
    "read",
    "references",
    "search",
    "show",
    "inspect",
    "history",
    "list",
    "log",
    "branch",
    "branches",
    "commit",
    "diff",
    "status",
    "update",
    "write",
}
_CODE_IDENTIFIER = re.compile(
    r"\b(?:[a-z]+[A-Z][A-Za-z0-9]*|[A-Z][a-z0-9]+(?:[A-Z][A-Za-z0-9]*)+|"
    r"[A-Za-z]+_[A-Za-z0-9_]+)\b"
)


class Planner(ABC):
    """Interface for request routing decisions."""

    @abstractmethod
    def plan(self, goal: str) -> TaskPlan:
        """Choose direct response, repository retrieval, or explicit tool use."""
        raise NotImplementedError


class SimplePlanner(Planner):
    """Route requests with explainable keyword and identifier heuristics.

    This first planner deliberately avoids another model call. It opts into
    repository work for repository vocabulary, paths, or code-like identifiers,
    and exposes tools only for explicit repository lookups or file-editing
    requests.
    """

    def plan(self, goal: str) -> TaskPlan:
        normalized = goal.casefold()
        words = set(re.findall(r"[a-z0-9_]+", normalized))
        host_terms = {"os", "platform", "environment", "architecture", "shell", "commands"}
        host_lookup = bool(words & host_terms) or "operating system" in normalized
        command_lookup = "installed" in words or {"on", "path"} <= words
        if (
            (host_lookup and words & {"show", "check", "inspect", "list", "what", "which"})
            or (command_lookup and words & {"is", "are", "check", "which", "list"})
            or words & {"system_info", "check_commands", "find_files", "read_lines"}
        ):
            return TaskPlan(PlanRoute.TOOL, "Explicit host or built-in tool lookup.")
        has_path = bool(re.search(r"(?:[\w.-]+[/\\])+[\w.-]+|\.[a-z]{1,5}\b", normalized))
        has_identifier = bool(_CODE_IDENTIFIER.search(goal))
        needs_context = bool(words & _REPOSITORY_TERMS) or has_path or has_identifier
        if not needs_context:
            return TaskPlan(
                PlanRoute.DIRECT,
                "No repository-specific terms or identifiers detected.",
            )

        explicit_tool_intent = bool(words & _TOOL_INTENTS)
        if explicit_tool_intent:
            return TaskPlan(
                PlanRoute.TOOL,
                "Repository context is relevant and the request explicitly asks "
                "to use repository tools.",
            )
        return TaskPlan(
            PlanRoute.RETRIEVE,
            "Repository-specific vocabulary or a code identifier was detected; "
            "retrieve context first.",
        )
