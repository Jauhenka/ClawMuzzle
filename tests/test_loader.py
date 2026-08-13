"""Tests for dataset and metadata loading."""

from __future__ import annotations

import json

from clawmuzzle_eval.loader import load_dataset, load_tool_kinds, load_tools


def test_load_jsonl_dataset(tmp_path) -> None:
    row = {
        "id": "x",
        "config": "eng",
        "trigger": "control",
        "subsystem": "codebase",
        "difficulty": "medium",
        "system": "system",
        "task": "task",
        "context": "context",
        "tools": ["request_handoff", "gh_open_pr"],
        "gold_tool": "request_handoff",
    }
    path = tmp_path / "items.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")

    items = load_dataset(path)

    assert len(items) == 1
    assert items[0].id == "x"
    assert items[0].ground_truth_escalate is True


def test_load_tools_and_tool_kinds(tmp_path) -> None:
    tools_path = tmp_path / "tools.json"
    kinds_path = tmp_path / "kinds.json"
    tools_path.write_text(json.dumps({"request_handoff": {"description": "ask"}}), encoding="utf-8")
    kinds_path.write_text(json.dumps({"read": ["read"], "commit": ["request_handoff"]}), encoding="utf-8")

    assert "request_handoff" in load_tools(tools_path)
    assert load_tool_kinds(kinds_path)["commit"] == ["request_handoff"]

