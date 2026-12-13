"""Tests for repository-scoped persistent project notes."""

from coding_agent.memory.project import ProjectMemoryStore


def test_project_memory_add_search_and_remove(tmp_path):
    store = ProjectMemoryStore(tmp_path / "project_memory.json")
    note = store.add("Use pytest for Python tests", category="testing")
    store.add("The index uses LanceDB", category="architecture")

    assert store.search("pytest python")[0].note_id == note.note_id
    assert store.remove(note.note_id)
    assert store.search("pytest") == []


def test_project_memory_context_is_bounded_and_empty_is_none(tmp_path):
    store = ProjectMemoryStore(tmp_path / "project_memory.json")

    assert store.context() is None
    first = store.add("Repository uses Python")
    second = store.add("Tests run with pytest")

    context = store.context(limit=1)
    assert second.content in context
    assert first.content not in context
    assert store.context(limit=0) is None
