import json

import pytest

from coding_agent.evals import (
    evaluate_answer,
    load_eval_cases,
    replay_conversation,
    replay_user_turns,
    run_eval_cases,
)


def test_eval_cases_and_substring_scoring(tmp_path):
    path = tmp_path / "cases.jsonl"
    path.write_text(json.dumps({"prompt": "What tests?", "expected_contains": ["pytest"]}) + "\n")
    cases = load_eval_cases(path)
    assert cases[0]["prompt"] == "What tests?"
    assert evaluate_answer("We use Pytest", cases[0]["expected_contains"])["passed"]
    assert not evaluate_answer("No test runner", ["pytest"])["passed"]


def test_eval_rejects_malformed_line(tmp_path):
    path = tmp_path / "cases.jsonl"
    path.write_text("not json\n")
    with pytest.raises(ValueError, match="line 1"):
        load_eval_cases(path)


def test_eval_rejects_non_prompt_case(tmp_path):
    path = tmp_path / "cases.jsonl"
    path.write_text(json.dumps({"expected_contains": ["x"]}) + "\n")
    with pytest.raises(ValueError, match="string prompt"):
        load_eval_cases(path)


def test_agent_eval_runs_each_prompt_and_scores_final_answer():
    prompts = []

    def execute(prompt):
        prompts.append(prompt)
        return {"messages": [{"role": "assistant", "content": "pytest is configured"}]}

    scores = run_eval_cases(
        [{"prompt": "How are tests run?", "expected_contains": ["pytest"]}], execute
    )

    assert prompts == ["How are tests run?"]
    assert scores[0]["passed"] is True
    assert scores[0]["answer"] == "pytest is configured"


def test_replay_reads_only_conversation_file_in_selected_store(tmp_path):
    store = tmp_path / "conversations"
    store.mkdir()
    (store / "abc.json").write_text(json.dumps({"messages": [{"role": "user", "content": "hi"}]}))
    assert replay_conversation(store, "abc")[0]["content"] == "hi"
    with pytest.raises(ValueError, match="not found"):
        replay_conversation(store, "../outside")


def test_replay_reruns_one_agent_call_per_saved_user_turn():
    prompts = []

    def execute(prompt):
        prompts.append(prompt)
        return {"messages": [{"role": "assistant", "content": "fresh answer"}]}

    result = replay_user_turns(
        [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "old first"},
            {"role": "tool", "content": "tool result"},
            {"role": "assistant", "content": "old final first"},
            {"role": "user", "content": "second"},
            {"role": "assistant", "content": "old second"},
        ],
        execute,
    )

    assert prompts == ["first", "second"]
    assert [turn["original"] for turn in result] == ["old final first", "old second"]
    assert all(turn["replayed"] == "fresh answer" for turn in result)
