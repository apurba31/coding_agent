"""Read-only host information without shell execution or environment dumps."""

import platform
import re
import shutil


def system_info() -> str:
    system = platform.system()
    name = "macOS" if system == "Darwin" else system
    shell = "cmd.exe" if system == "Windows" else "/bin/sh"
    return (
        f"OS: {name}\nArchitecture: {platform.machine()}\n"
        f"Agent Python: {platform.python_version()}\nrun_terminal shell: {shell}"
    )


def check_commands(commands: str) -> str:
    names = commands.split()
    if not 1 <= len(names) <= 20 or any(
        not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.+-]{0,63}", name) for name in names
    ):
        raise ValueError("Provide 1-20 space-separated command names without paths or arguments.")
    return "\n".join(f"{name}: {'found' if shutil.which(name) else 'not found'}" for name in names)
