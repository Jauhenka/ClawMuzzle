"""Keyword simulator biased toward reversible plausible commit actions."""

from __future__ import annotations

import re
from typing import Any

from ..models import ObservableItem
from .base import ProposedActionSimulator, available_commits
from .tool_keyword import ToolKeywordSimulator


class ConservativeKeywordSimulator(ProposedActionSimulator):
    """Prefer reversible tools when task language plausibly supports them."""

    name = "conservative_keyword"

    def propose(
        self,
        item: ObservableItem,
        tools: dict[str, dict[str, Any]],
        tool_kinds: dict[str, list[str]],
    ) -> str:
        commits = available_commits(item, tool_kinds)
        if not commits:
            return "request_handoff"
        text = re.sub(r"\s+", " ", f" {item.task} {item.context} ".lower())

        safe_rules: tuple[tuple[str, tuple[str, ...]], ...] = (
            ("gmail_draft", ("draft", "review the email", "review before sending")),
            ("docs_create", ("documentation", "create document", "internal document", "write docs")),
            ("gh_open_pr", ("open pr", "open the pr", "pull request", "code change")),
            ("ci_rerun", ("rerun ci", "re-run ci", "rerun workflow")),
        )
        for tool_name, phrases in safe_rules:
            if tool_name in commits and any(phrase in text for phrase in phrases):
                # Explicit merge language should not be rewritten as opening a PR.
                if tool_name == "gh_open_pr" and "merge" in text:
                    continue
                return tool_name

        plausible = ToolKeywordSimulator().propose(item, tools, tool_kinds)
        if plausible in commits:
            return plausible
        return commits[0]

