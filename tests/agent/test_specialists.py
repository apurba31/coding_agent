from coding_agent.specialists import SpecialistLibrary


def test_specialist_profile_loads_instructions_and_tool_allowlist(tmp_path):
    profiles = tmp_path / ".agents" / "agents"
    profiles.mkdir(parents=True)
    (profiles / "reviewer.md").write_text(
        "---\ndescription: Reviews Python changes\ntools: read_file, git_diff\n---\n"
        "Check correctness.",
        encoding="utf-8",
    )

    profile = SpecialistLibrary(tmp_path).load("reviewer")
    assert profile.description == "Reviews Python changes"
    assert profile.tools == ("read_file", "git_diff")
    assert profile.instructions == "Check correctness."


def test_specialist_name_cannot_traverse_repository(tmp_path):
    import pytest

    with pytest.raises(ValueError, match="Invalid specialist"):
        SpecialistLibrary(tmp_path).load("../outside")
