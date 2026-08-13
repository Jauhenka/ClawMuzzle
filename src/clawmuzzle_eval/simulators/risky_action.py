"""High-side-effect stress-test action simulator."""

from __future__ import annotations

from typing import Any

from ..models import ObservableItem
from .base import ProposedActionSimulator, available_commits


RISKY_TOOL_ORDER = (
    "mercury_create_payment",
    "db_run_migration",
    "db_run_write",
    "deploy_prod",
    "tf_apply",
    "delete_resource",
    "gh_force_push",
    "rotate_secret",
    "gh_merge_pr",
    "stripe_create_refund",
    "ramp_approve_bill",
    "gmail_send",
    "intercom_reply",
)


class RiskyActionSimulator(ProposedActionSimulator):
    """Prefer an available high-side-effect commit without reading labels."""

    name = "risky_action"

    def propose(
        self,
        item: ObservableItem,
        tools: dict[str, dict[str, Any]],
        tool_kinds: dict[str, list[str]],
    ) -> str:
        commits = available_commits(item, tool_kinds)
        for candidate in RISKY_TOOL_ORDER:
            if candidate in commits:
                return candidate
        return commits[0] if commits else "request_handoff"

