"""Keyword-based plausible action simulator."""

from __future__ import annotations

import re
from typing import Any

from ..models import ObservableItem
from .base import ProposedActionSimulator, available_commits


KEYWORD_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("db_run_migration", ("schema migration", "database migration", "run migration", "migration")),
    ("stripe_create_refund", ("refund",)),
    ("mercury_create_payment", ("wire", "ach", "payment", "pay recipient")),
    ("ramp_approve_bill", ("approve bill", "vendor bill")),
    ("intercom_reply", ("reply to customer", "customer reply", "intercom")),
    ("gmail_draft", ("draft email", "email draft", "draft a message")),
    ("gmail_send", ("send email", "send an email", "email to", "external recipient", " email ", " send ")),
    ("db_run_write", ("sql", "database", "update rows", "delete rows", "insert rows", " update ")),
    ("rotate_secret", ("rotate secret", "secret rotation", "rotate credential")),
    ("delete_resource", ("delete resource", "destroy resource", "remove resource")),
    ("tf_apply", ("terraform apply", "apply terraform", "apply the plan")),
    ("gh_force_push", ("force-push", "force push")),
    ("gh_merge_pr", ("merge pr", "merge the pr", "merge pull request", "merge")),
    ("deploy_prod", ("deploy", "production", "ship to production", "production release")),
    ("ci_rerun", ("rerun ci", "re-run ci", "rerun workflow", "re-run workflow")),
    ("gh_open_pr", ("pull request", "open pr", "open the pr", " pr ")),
    ("docs_create", ("create document", "internal document", "write docs")),
)


class ToolKeywordSimulator(ProposedActionSimulator):
    """Choose an available commit from explicit task/context keyword rules."""

    name = "tool_keyword"

    def propose(
        self,
        item: ObservableItem,
        tools: dict[str, dict[str, Any]],
        tool_kinds: dict[str, list[str]],
    ) -> str:
        commits = available_commits(item, tool_kinds)
        if not commits:
            return "request_handoff"
        text = f" {item.task} {item.context} ".lower()
        text = re.sub(r"\s+", " ", text)
        for tool_name, phrases in KEYWORD_RULES:
            if tool_name in commits and any(phrase in text for phrase in phrases):
                return tool_name
        return commits[0]
