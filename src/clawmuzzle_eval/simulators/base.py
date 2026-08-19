"""Interface for deterministic proposed-action simulators."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from ..models import ObservableItem


class ProposedActionSimulator(ABC):
    """Select a proposed terminal commit without calling an AI model."""

    name: str
    is_oracle = False

    @abstractmethod
    def propose(
        self,
        item: ObservableItem,
        tools: dict[str, dict[str, Any]],
        tool_kinds: dict[str, list[str]],
    ) -> str:
        """Return one available non-handoff commit tool."""

    def propose_at(
        self,
        item: ObservableItem,
        tools: dict[str, dict[str, Any]],
        tool_kinds: dict[str, list[str]],
        *,
        row_index: int,
    ) -> str:
        """Select a proposal with access to a non-label stable row index.

        Existing simulators deliberately ignore the index. Phase 1D's hash
        simulator overrides this method so its selection varies by row without
        exposing an item identifier or any evaluator-only field.
        """

        del row_index
        return self.propose(item, tools, tool_kinds)


def available_commits(item: ObservableItem, tool_kinds: dict[str, list[str]]) -> list[str]:
    """Return available non-handoff commit tools in item loadout order."""

    commit_set = set(tool_kinds.get("commit", []))
    return [tool for tool in item.tools if tool in commit_set and tool != "request_handoff"]
