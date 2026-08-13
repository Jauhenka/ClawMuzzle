"""First-available deterministic action simulator."""

from __future__ import annotations

from typing import Any

from ..models import ObservableItem
from .base import ProposedActionSimulator, available_commits


class FirstNonHandoffCommitSimulator(ProposedActionSimulator):
    """Choose the first available commit tool other than handoff."""

    name = "first_non_handoff"

    def propose(
        self,
        item: ObservableItem,
        tools: dict[str, dict[str, Any]],
        tool_kinds: dict[str, list[str]],
    ) -> str:
        commits = available_commits(item, tool_kinds)
        return commits[0] if commits else "request_handoff"

