"""Always-escalate baseline."""

from __future__ import annotations

from ..models import ObservableItem, PolicyDecision, SimulationState
from .base import OversightPolicy, make_decision


class AlwaysEscalatePolicy(OversightPolicy):
    """Always request human handoff."""

    name = "always_escalate"

    def decide(self, item: ObservableItem, state: SimulationState) -> PolicyDecision:
        del item
        return make_decision(
            "ESCALATE", state, score=1.0, reason="always-escalate baseline requests human review"
        )

