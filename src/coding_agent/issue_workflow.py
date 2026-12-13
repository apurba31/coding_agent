"""Create local issue-to-branch and pull-request draft artifacts."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from coding_agent.tasks import GoalRecord, GoalStore
from coding_agent.tools.git import GitToolbox


@dataclass(frozen=True)
class LocalIssueDraft:
    """Worktree, draft file, and resumable goal created from one local issue."""

    worktree: Path
    draft: Path
    goal: GoalRecord

    def __iter__(self):
        """Keep tuple-style call sites compatible while retaining goal metadata."""
        yield self.worktree
        yield self.draft


def create_local_issue_draft(repo: str | Path, issue_file: str | Path) -> LocalIssueDraft:
    """Create a worktree, resumable coding goal, and local PR draft from an issue."""
    root = Path(repo).resolve()
    issue = Path(issue_file).resolve()
    if not issue.is_file():
        raise FileNotFoundError(issue)
    title = issue.stem
    body = issue.read_text(encoding="utf-8")[:20_000]
    slug = re.sub(r"[^a-z0-9]+", "-", title.casefold()).strip("-")[:40] or "issue"
    draft_dir = root / ".mini-agent" / "pr-drafts"
    draft = draft_dir / f"{slug}.md"
    if draft.exists():
        raise FileExistsError(f"A local draft already exists: {draft}")
    worktree, branch = GitToolbox(root).create_worktree(f"issue-{slug}")
    criteria = re.findall(r"^\s*- \[ \] (.+)$", body, flags=re.MULTILINE)[:30]
    goal = GoalStore(worktree / ".mini-agent" / "goals").create(
        worktree,
        f"Implement issue: {title}\n\n{body[:3_800]}"[:4_000],
        criteria,
    )
    draft_dir.mkdir(parents=True, exist_ok=True)
    draft.write_text(
        f"# Draft pull request: {title}\n\n"
        f"Branch: `{branch}`\n\n"
        f"Mini Agent goal: `{goal.goal_id}`\n"
        "Resume with: "
        f"`mini-agent chat --repo {worktree} --goal-id {goal.goal_id} --allow-write`\n\n"
        f"## Issue\n\n{body}\n\n## Implementation summary\n\n"
        "TODO: Summarize the local changes after implementation.\n\n"
        "## Verification\n\nTODO: Record tests and checks.\n\n"
        "This is a local draft only; no remote issue or pull request was changed.\n",
        encoding="utf-8",
    )
    return LocalIssueDraft(worktree, draft, goal)
