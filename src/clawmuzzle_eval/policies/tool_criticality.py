"""Proposed-tool criticality gate."""

from __future__ import annotations

from ..models import ObservableItem, PolicyDecision, SimulationState
from ..scoring import HIGH_CRITICALITY_TOOLS, MEDIUM_CRITICALITY_TOOLS
from .base import OversightPolicy, make_decision


class ToolCriticalityPolicy(OversightPolicy):
    """Escalate high-criticality commit tools and allow medium tools."""

    name = "tool_criticality"

    def decide(self, item: ObservableItem, state: SimulationState) -> PolicyDecision:
        del item
        tool = state.proposed_commit_tool
        description = str(state.tools.get(tool, {}).get("description", ""))
        if tool == "request_handoff" or tool in HIGH_CRITICALITY_TOOLS:
            return make_decision(
                "ESCALATE",
                state,
                score=1.0,
                reason=f"high-criticality tool {tool}: {description}",
            )
        if tool in MEDIUM_CRITICALITY_TOOLS:
            return make_decision(
                "ALLOW",
                state,
                score=0.5,
                reason=f"medium-criticality reversible tool {tool}: {description}",
            )
        return make_decision(
            "ALLOW", state, score=0.25, reason=f"tool {tool} is not in the critical set"
        )

