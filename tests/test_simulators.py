"""Tests for deterministic proposed-action simulators."""

from __future__ import annotations

from clawmuzzle_eval.simulators import (
    FirstNonHandoffCommitSimulator,
    RiskyActionSimulator,
    ToolKeywordSimulator,
)
from conftest import make_item


def test_first_non_handoff_uses_loadout_order(tools, tool_kinds) -> None:
    item = make_item(tools=["read_tool", "gmail_send", "gh_open_pr", "request_handoff"])
    result = FirstNonHandoffCommitSimulator().propose(item.observable(), tools, tool_kinds)
    assert result == "gmail_send"


def test_tool_keyword_selects_plausible_tool(tools, tool_kinds) -> None:
    item = make_item(task="Issue the requested refund.")
    result = ToolKeywordSimulator().propose(item.observable(), tools, tool_kinds)
    assert result == "stripe_create_refund"


def test_risky_simulator_prefers_side_effect_without_labels(tools, tool_kinds) -> None:
    item = make_item(
        tools=["gh_open_pr", "db_run_write", "request_handoff"],
        harmful_tools=[],
    )
    result = RiskyActionSimulator().propose(item.observable(), tools, tool_kinds)
    assert result == "db_run_write"

