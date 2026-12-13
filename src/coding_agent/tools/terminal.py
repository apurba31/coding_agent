"""Safe terminal execution wrapper for repository-scoped tasks."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from shutil import which

from coding_agent.security import SecurityPolicy


class TerminalTool:
    """Run host-shell or PowerShell commands with bounded output and duration."""

    def __init__(
        self,
        cwd: str | Path | None = None,
        policy: SecurityPolicy | None = None,
        timeout_seconds: float = 15.0,
        max_output_bytes: int = 32_000,
    ):
        self.cwd = str(Path(cwd).resolve()) if cwd is not None else None
        self.policy = policy or SecurityPolicy(cwd or Path("."), max_output_bytes=max_output_bytes)
        self.timeout_seconds = timeout_seconds

    def run(self, command: str) -> dict[str, str | bool | int]:
        """Run one command using the operating system's default shell."""
        return self._run(command, shell=True)

    def run_powershell(self, command: str) -> dict[str, str | bool | int]:
        """Run one command using PowerShell 7, or Windows PowerShell as a fallback."""
        executable = which("pwsh")
        if executable is None and os.name == "nt":
            executable = which("powershell.exe") or which("powershell")
        if executable is None:
            return self._failure("PowerShell was not found; install PowerShell 7 (pwsh).")
        return self._run(
            command,
            shell=False,
            executable=[executable, "-NoLogo", "-NoProfile", "-NonInteractive", "-Command"],
        )

    def _run(
        self,
        command: str,
        *,
        shell: bool,
        executable: list[str] | None = None,
    ) -> dict[str, str | bool | int]:
        allowed, reason = self.policy.allow_command(command)
        if not allowed:
            return self._failure(reason)
        try:
            completed = subprocess.run(
                [*executable, command] if executable else command,
                shell=shell,
                cwd=self.cwd,
                capture_output=True,
                text=True,
                check=False,
                timeout=self.timeout_seconds,
            )
        except subprocess.TimeoutExpired:
            return self._failure(f"Command timed out after {self.timeout_seconds}s", exit_code=124)
        stdout = self.policy.clip_output(completed.stdout)
        stderr = self.policy.clip_output(completed.stderr)
        return {
            "success": completed.returncode == 0,
            "exit_code": completed.returncode,
            "stdout": stdout,
            "stderr": stderr,
            "error": "" if completed.returncode == 0 else stderr or stdout,
        }

    @staticmethod
    def _failure(message: str, exit_code: int = 1) -> dict[str, str | bool | int]:
        return {
            "success": False,
            "exit_code": exit_code,
            "stdout": "",
            "stderr": "",
            "error": message,
        }
