"""Local JSONL evaluation case and replay utilities."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any


def load_eval_cases(path: str | Path) -> list[dict[str, Any]]:
    """Load local cases, each with prompt and expected_contains fields."""
    cases = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            case = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid eval JSON on line {line_number}") from error
        if not isinstance(case, dict) or not isinstance(case.get("prompt"), str):
            raise ValueError(f"Eval line {line_number} needs a string prompt")
        cases.append(case)
    return cases


def evaluate_answer(answer: str, expected_contains: list[str]) -> dict[str, Any]:
    """Score deterministic expected-substring checks for an answer."""
    missing = [item for item in expected_contains if item.casefold() not in answer.casefold()]
    return {"passed": not missing, "missing": missing, "checks": len(expected_contains)}


def run_eval_cases(
    cases: list[dict[str, Any]], execute: Callable[[str], Any]
) -> list[dict[str, Any]]:
    """Run each prompt through an agent callback and score its final answer."""
    results = []
    for case in cases:
        state = execute(case["prompt"])
        messages = state.get("messages", []) if isinstance(state, dict) else []
        answer = _last_assistant_message(messages)
        score = evaluate_answer(answer, case.get("expected_contains", []))
        results.append({"prompt": case["prompt"], "answer": answer, **score})
    return results


def replay_user_turns(
    messages: list[dict[str, Any]], execute: Callable[[str], Any]
) -> list[dict[str, str]]:
    """Rerun each saved user turn once and pair the answer with its saved reply."""
    turns: list[tuple[str, str]] = []
    prompt: str | None = None
    assistant_responses: list[str] = []
    for message in messages:
        role = message.get("role")
        content = str(message.get("content", ""))
        if role == "user":
            if prompt is not None:
                turns.append((prompt, assistant_responses[-1] if assistant_responses else ""))
            prompt = content
            assistant_responses = []
        elif role == "assistant" and prompt is not None and content:
            assistant_responses.append(content)
    if prompt is not None:
        turns.append((prompt, assistant_responses[-1] if assistant_responses else ""))

    results = []
    for request, original in turns:
        state = execute(request)
        response_messages = state.get("messages", []) if isinstance(state, dict) else []
        results.append(
            {
                "prompt": request,
                "original": original,
                "replayed": _last_assistant_message(response_messages),
            }
        )
    return results


def _last_assistant_message(messages: list[dict[str, Any]]) -> str:
    return next(
        (
            str(message.get("content", ""))
            for message in reversed(messages)
            if message.get("role") == "assistant" and message.get("content")
        ),
        "",
    )


def replay_conversation(path: str | Path, conversation_id: str) -> list[dict[str, Any]]:
    """Return a saved local conversation transcript for inspection/replay tools."""
    target = Path(path).resolve() / f"{conversation_id}.json"
    if not target.is_file() or not target.resolve().is_relative_to(Path(path).resolve()):
        raise ValueError("Conversation was not found in the selected local store")
    data = json.loads(target.read_text(encoding="utf-8"))
    messages = data.get("messages") if isinstance(data, dict) else None
    if not isinstance(messages, list):
        raise ValueError("Saved conversation has no message list")
    return messages
