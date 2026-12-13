"""Tests for durable goal records and progress tracking."""

import pytest

from coding_agent.tasks import GoalStore


def test_goal_store_round_trips_criteria_updates_and_conversation(tmp_path):
    store = GoalStore(tmp_path / "goals")
    goal = store.create(tmp_path, "Add durable tasks", ["Criteria are saved"])

    store.link_conversation(goal.goal_id, "conversation-1")
    store.add_update(goal.goal_id, "Implement the store", "Store created", "SUCCESS")
    loaded = store.get(goal.goal_id)

    assert loaded.objective == "Add durable tasks"
    assert loaded.acceptance_criteria == ["Criteria are saved"]
    assert loaded.conversation_id == "conversation-1"
    assert loaded.updates[0].request == "Implement the store"
    assert store.list()[0].goal_id == goal.goal_id


def test_goal_store_validates_status_and_goal_id(tmp_path):
    store = GoalStore(tmp_path / "goals")
    goal = store.create(tmp_path, "Persist a goal")

    assert store.set_status(goal.goal_id, "paused").status == "paused"
    with pytest.raises(ValueError, match="Status must be"):
        store.set_status(goal.goal_id, "done")
    with pytest.raises(ValueError, match="Goal ID"):
        store.get("../secrets")


def test_goal_context_includes_criteria_and_recent_progress(tmp_path):
    store = GoalStore(tmp_path / "goals")
    goal = store.create(tmp_path, "Ship the feature", ["CLI works"])
    store.add_update(goal.goal_id, "Build CLI", "CLI entry point added", "SUCCESS")

    context = store.context(store.get(goal.goal_id))

    assert "Ship the feature" in context
    assert "CLI works" in context
    assert "CLI entry point added" in context
