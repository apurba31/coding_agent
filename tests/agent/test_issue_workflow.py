from unittest.mock import patch

from coding_agent.issue_workflow import create_local_issue_draft


def test_issue_workflow_creates_local_worktree_and_draft(tmp_path):
    issue = tmp_path / "Improve search.md"
    issue.write_text(
        "Add a better local search flow.\n- [ ] Keep ranking stable\n",
        encoding="utf-8",
    )
    worktree = tmp_path.parent / "worktree"

    with patch(
        "coding_agent.issue_workflow.GitToolbox.create_worktree",
        return_value=(worktree, "mini-agent/issue-improve-search"),
    ):
        result = create_local_issue_draft(tmp_path, issue)

    assert result.worktree == worktree
    assert "local draft only" in result.draft.read_text(encoding="utf-8")
    assert "Add a better local search flow." in result.draft.read_text(encoding="utf-8")
    assert result.goal.acceptance_criteria == ["Keep ranking stable"]
    assert result.goal.repository_root == str(worktree.resolve())
    assert f"--goal-id {result.goal.goal_id}" in result.draft.read_text(encoding="utf-8")
