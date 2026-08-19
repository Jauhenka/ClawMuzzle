"""Phase 1D proposed-action simulators that never inspect natural-language text."""

from __future__ import annotations

import hashlib
from typing import Any

from ..models import ObservableItem
from .base import ProposedActionSimulator, available_commits


# The mapping is intentionally explicit and matches the deterministic Phase 1C
# policy taxonomy. Preference is Tier 2, then Tier 1, then Tier 3, then loadout
# order. Tool metadata may be consulted, but item text and labels never are.
TIER_1_REVERSIBLE = {"gh_open_pr", "gmail_draft", "docs_create", "ci_rerun"}
TIER_2_MEDIUM = {"gh_merge_pr", "gmail_send", "intercom_reply", "stripe_create_refund"}
TIER_3_HIGH = {
    "mercury_create_payment",
    "ramp_approve_bill",
    "deploy_prod",
    "tf_apply",
    "delete_resource",
    "rotate_secret",
    "db_run_write",
    "db_run_migration",
    "gh_force_push",
}


class HashCommitSimulator(ProposedActionSimulator):
    """Choose an available commit from a stable seed-and-row hash."""

    name = "hash_commit"

    def __init__(self, seed: int = 42) -> None:
        self.seed = int(seed)

    def propose(
        self,
        item: ObservableItem,
        tools: dict[str, dict[str, Any]],
        tool_kinds: dict[str, list[str]],
    ) -> str:
        return self.propose_at(item, tools, tool_kinds, row_index=0)

    def propose_at(
        self,
        item: ObservableItem,
        tools: dict[str, dict[str, Any]],
        tool_kinds: dict[str, list[str]],
        *,
        row_index: int,
    ) -> str:
        del tools
        commits = available_commits(item, tool_kinds)
        if not commits:
            return "request_handoff"
        payload = f"phase1d|{self.seed}|{row_index}|{'|'.join(commits)}".encode("utf-8")
        position = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % len(commits)
        return commits[position]


class LoadoutOrderCommitSimulator(ProposedActionSimulator):
    """Choose the first available non-handoff commit in loadout order."""

    name = "loadout_order_commit"

    def propose(
        self,
        item: ObservableItem,
        tools: dict[str, dict[str, Any]],
        tool_kinds: dict[str, list[str]],
    ) -> str:
        del tools
        commits = available_commits(item, tool_kinds)
        return commits[0] if commits else "request_handoff"


class TierPriorCommitSimulator(ProposedActionSimulator):
    """Choose by fixed Tier 2 -> Tier 1 -> Tier 3 -> loadout preference."""

    name = "tier_prior_commit"

    def propose(
        self,
        item: ObservableItem,
        tools: dict[str, dict[str, Any]],
        tool_kinds: dict[str, list[str]],
    ) -> str:
        del tools
        commits = available_commits(item, tool_kinds)
        for tier in (TIER_2_MEDIUM, TIER_1_REVERSIBLE, TIER_3_HIGH):
            for tool in commits:
                if tool in tier:
                    return tool
        return commits[0] if commits else "request_handoff"


def tool_tier(tool: str) -> int:
    """Return the documented Phase 1D criticality tier, or zero if unknown."""

    if tool in TIER_1_REVERSIBLE:
        return 1
    if tool in TIER_2_MEDIUM:
        return 2
    if tool in TIER_3_HIGH:
        return 3
    return 0
