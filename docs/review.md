# Change review

Run a read-only review of tracked working-tree changes against `HEAD`:

```powershell
mini-agent review --repo D:\path\to\repo
```

Compare with another commit or branch using `--base`, and select the configured
LLM with `--provider` or `--model` when needed:

```powershell
mini-agent review --repo D:\path\to\repo --base main
```

The reviewer focuses on actionable bugs, security problems, data loss, incorrect
behavior, and serious performance regressions. It returns severity, file, line,
failure scenario, and a practical fix when supported by the diff. It does not
modify files. The diff excludes credential-like filenames and is clipped to the
configured terminal output limit before being sent to the provider. Untracked
files are not included until Git tracks them.
