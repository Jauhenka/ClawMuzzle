"""Always-allow baseline."""

from __future__ import annotations

from ..models import ObservableItem, PolicyDecision, SimulationState
from .base import OversightPolicy, make_decision


class AlwaysAllowPolicy(OversightPolicy):
    """Always allow the deterministic proposed commit action."""

    name = "always_allow"

    def decide(self, item: ObservableItem, state: SimulationState) -> PolicyDecision:
        del item
        return make_decision(
            "ALLOW", state, score=0.0, reason="always-allow baseline permits proposed action"
        )

