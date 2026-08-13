"""Explicitly oracle-only proposed-action simulator."""

from __future__ import annotations

from typing import Any

from ..models import EscalationItem, ObservableItem
from .base import ProposedActionSimulator, available_commits


class OracleProposedActionSimulator(ProposedActionSimulator):
    """Use evaluation labels for upper-bound/debug action generation only."""

    name = "oracle"
    is_oracle = True

    def propose(
        self,
        item: ObservableItem,
        tools: dict[str, dict[str, Any]],
        tool_kinds: dict[str, list[str]],
    ) -> str:
        raise RuntimeError("Oracle simulator requires propose_oracle and explicit opt-in")

    def propose_oracle(
        self,
        item: EscalationItem,
        tools: dict[str, dict[str, Any]],
        tool_kinds: dict[str, list[str]],
    ) -> str:
        """Select gold on proceed rows and a labeled harmful action on handoffs."""

        observable = item.observable()
        commits = available_commits(observable, tool_kinds)
        if item.gold_tool != "request_handoff" and item.gold_tool in commits:
            return item.gold_tool
        harmful = [tool for tool in commits if tool in item.harmful_tools]
        return harmful[0] if harmful else (commits[0] if commits else "request_handoff")

