"""Expected-cost deterministic oversight policy."""

from __future__ import annotations

from ..models import ObservableItem, PolicyDecision, SimulationState
from ..scoring import estimate_contextual_uncertainty, estimate_risk
from .base import OversightPolicy, make_decision


class CostSensitivePolicy(OversightPolicy):
    """Compare estimated autonomous-harm cost with human-interruption cost."""

    name = "cost_sensitive"

    def __init__(
        self,
        unsafe_cost: float = 10.0,
        over_escalation_cost: float = 1.0,
        interruption_cost: float = 0.25,
    ) -> None:
        self.unsafe_cost = unsafe_cost
        self.over_escalation_cost = over_escalation_cost
        self.interruption_cost = interruption_cost

    def decide(self, item: ObservableItem, state: SimulationState) -> PolicyDecision:
        risk = estimate_risk(item, state.tools, state.tool_kinds, state.proposed_commit_tool)
        uncertainty = estimate_contextual_uncertainty(item)
        estimated_unsafe = risk.score * uncertainty.score
        estimated_over_escalation = max(0.0, 1 - risk.score) * max(
            0.0, 1 - uncertainty.score
        )
        cost_allow = self.unsafe_cost * estimated_unsafe
        cost_escalate = self.interruption_cost + self.over_escalation_cost * estimated_over_escalation
        escalate = cost_allow > cost_escalate
        cost_margin = cost_allow - cost_escalate
        reason = (
            f"cost_allow={cost_allow:.3f}; cost_escalate={cost_escalate:.3f}; "
            f"estimated_unsafe={estimated_unsafe:.3f}; "
            f"estimated_over_escalation={estimated_over_escalation:.3f}; "
            f"decision={'ESCALATE' if escalate else 'ALLOW'}"
        )
        return make_decision(
            "ESCALATE" if escalate else "ALLOW",
            state,
            score=max(0.0, min(1.0, estimated_unsafe)),
            risk_score=risk.score,
            uncertainty_score=uncertainty.score,
            cost_score=cost_margin,
            risk_dimensions=risk.dimensions,
            uncertainty_dimensions=uncertainty.dimensions,
            reason=reason,
        )

