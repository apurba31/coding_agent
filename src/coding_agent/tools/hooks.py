"""Opt-in, shell-free tool lifecycle hooks configured by the repository owner."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from coding_agent.security import SecurityPolicy

from .models import ToolCall, ToolResult

_MAX_CONFIG_BYTES = 32_000
_MAX_HOOKS = 32


@dataclass(frozen=True)
class ToolHook:
    event: str
    tool: str
    command: tuple[str, ...]


class ToolHookRunner:
    """Run explicit before/after tool commands with JSON input on stdin."""

    def __init__(
        self,
        repo_root: str | Path,
        hooks: list[ToolHook],
        timeout_seconds: float = 15.0,
        max_output_bytes: int = 32_000,
    ) -> None:
        self.root = Path(repo_root).resolve()
        self.policy = SecurityPolicy(self.root, max_output_bytes=max_output_bytes)
        self.hooks = tuple(hooks)
        self.timeout_seconds = timeout_seconds

    @classmethod
    def from_file(
        cls,
        repo_root: str | Path,
        config_path: str | Path | None = None,
        timeout_seconds: float = 15.0,
        max_output_bytes: int = 32_000,
    ) -> ToolHookRunner:
        """Load and validate `.mini-agent/hooks.json` or an explicit in-repo file."""
        root = Path(repo_root).resolve()
        policy = SecurityPolicy(root)
        path = policy.allow_read(config_path or root / ".mini-agent" / "hooks.json")
        if not path.is_file():
            raise FileNotFoundError(f"Hook configuration not found: {path}")
        if path.stat().st_size > _MAX_CONFIG_BYTES:
            raise ValueError("Hook configuration exceeds 32 KB")
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise ValueError(f"Unable to read hook configuration: {error}") from error
        if not isinstance(payload, dict) or not isinstance(payload.get("hooks"), list):
            raise ValueError("Hook configuration must contain a 'hooks' array")
        if len(payload["hooks"]) > _MAX_HOOKS:
            raise ValueError(f"Hook configuration supports at most {_MAX_HOOKS} hooks")

        hooks: list[ToolHook] = []
        for item in payload["hooks"]:
            if not isinstance(item, dict):
                raise ValueError("Each hook must be an object")
            event = item.get("event")
            tool = item.get("tool")
            command = item.get("command")
            if event not in {"before_tool", "after_tool"}:
                raise ValueError("Hook event must be 'before_tool' or 'after_tool'")
            if not isinstance(tool, str) or not tool or len(tool) > 64:
                raise ValueError("Hook tool must be a tool name or '*'")
            if (
                not isinstance(command, list)
                or not command
                or len(command) > 32
                or any(not isinstance(part, str) or not part for part in command)
            ):
                raise ValueError("Hook command must be a non-empty argv array of up to 32 strings")
            hooks.append(ToolHook(event, tool, tuple(command)))
        return cls(root, hooks, timeout_seconds, max_output_bytes)

    @property
    def count(self) -> int:
        return len(self.hooks)

    def before_tool(self, tool_call: ToolCall) -> str | None:
        """Run matching gates; the first non-zero hook blocks tool execution."""
        payload = self._payload(tool_call, event="before_tool")
        for hook in self._matching("before_tool", tool_call.tool_name):
            try:
                outcome = self._run(hook, payload)
            except (OSError, subprocess.TimeoutExpired) as error:
                return f"Pre-tool hook blocked {tool_call.tool_name}: {error}"
            if outcome.returncode != 0:
                detail = self._detail(outcome)
                return (
                    f"Pre-tool hook blocked {tool_call.tool_name} "
                    f"(exit code {outcome.returncode}): {detail}"
                )
        return None

    def after_tool(self, tool_call: ToolCall, result: ToolResult) -> list[str]:
        """Run matching observers; failures become warnings after the action."""
        payload = self._payload(tool_call, event="after_tool")
        payload["outcome"] = {
            "success": result.success,
            "error": result.error,
            "result_type": type(result.result).__name__ if result.result is not None else None,
        }
        warnings: list[str] = []
        for hook in self._matching("after_tool", tool_call.tool_name):
            try:
                outcome = self._run(hook, payload)
                if outcome.returncode != 0:
                    warnings.append(
                        f"Post-tool hook exited {outcome.returncode}: {self._detail(outcome)}"
                    )
            except (OSError, subprocess.TimeoutExpired) as error:
                warnings.append(f"Post-tool hook could not run: {error}")
        return warnings

    def _matching(self, event: str, tool: str) -> tuple[ToolHook, ...]:
        return tuple(
            hook for hook in self.hooks if hook.event == event and hook.tool in {"*", tool}
        )

    def _payload(self, tool_call: ToolCall, event: str) -> dict[str, Any]:
        safe_arguments: dict[str, Any] = {}
        for key, value in tool_call.arguments.items():
            lowered = key.casefold()
            if key == "content":
                safe_arguments[key] = {"redacted": True, "characters": len(str(value))}
            elif any(marker in lowered for marker in ("secret", "password", "token", "credential")):
                safe_arguments[key] = "[redacted]"
            else:
                safe_arguments[key] = value
        return {"event": event, "tool": tool_call.tool_name, "arguments": safe_arguments}

    def _run(self, hook: ToolHook, payload: dict[str, Any]) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            hook.command,
            cwd=self.root,
            input=json.dumps(payload, ensure_ascii=False),
            text=True,
            capture_output=True,
            timeout=self.timeout_seconds,
            check=False,
            shell=False,
        )

    def _detail(self, outcome: subprocess.CompletedProcess[str]) -> str:
        detail = "\n".join(part for part in (outcome.stdout, outcome.stderr) if part.strip())
        return self.policy.clip_output(detail.strip() or "(hook returned no output)")
