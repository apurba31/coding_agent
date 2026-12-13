# Tool lifecycle hooks

Repository hooks can approve or block a tool before it runs, then inspect the
outcome after it finishes. Hooks are disabled unless chat starts with
`--allow-hooks`.

Create `.mini-agent/hooks.json` in the selected repository:

```json
{
  "hooks": [
    {
      "event": "before_tool",
      "tool": "write_file",
      "command": ["python", "scripts/check_write_request.py"]
    },
    {
      "event": "after_tool",
      "tool": "run_tests",
      "command": ["python", "scripts/summarize_test_run.py"]
    }
  ]
}
```

Each command is an argument array, runs from the repository root without a
shell, and receives one JSON object on stdin containing the event, tool name,
and arguments. File content and arguments named like credentials are redacted.
For `before_tool`, exit code 0 permits execution and any other exit code blocks
the tool. A failing or timed-out `after_tool` hook adds a warning to the tool
result; the tool's already completed action remains recorded as completed.

Hooks have a bounded timeout and output size from the normal terminal settings.
They run with the permissions of the Mini Code Agent process, so enable them
only for repositories whose hook configuration you trust.
