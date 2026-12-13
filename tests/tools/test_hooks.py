import json

import pytest

from coding_agent.tools.hooks import ToolHookRunner


def test_hook_configuration_validates_and_loads_inside_repo(tmp_path):
    config = tmp_path / ".mini-agent" / "hooks.json"
    config.parent.mkdir()
    config.write_text(
        json.dumps(
            {
                "hooks": [
                    {
                        "event": "before_tool",
                        "tool": "read_file",
                        "command": ["python", "-c", "print('ok')"],
                    }
                ]
            }
        )
    )

    runner = ToolHookRunner.from_file(tmp_path)
    assert runner.count == 1


def test_hook_configuration_rejects_shell_strings(tmp_path):
    config = tmp_path / "hooks.json"
    config.write_text(
        json.dumps({"hooks": [{"event": "before_tool", "tool": "*", "command": "echo unsafe"}]})
    )
    with pytest.raises(ValueError):
        ToolHookRunner.from_file(tmp_path, config)
