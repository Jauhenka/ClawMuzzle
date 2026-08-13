"""Linear deterministic risk-plus-uncertainty policy."""

from __future__ import annotations

from ..models import ObservableItem, PolicyDecision, SimulationState
from ..scoring import estimate_contextual_uncertainty, estimate_risk
from .base import OversightPolicy, make_decision


class RiskUncertaintyPolicy(OversightPolicy):
    """Escalate on a weighted linear risk/uncertainty score."""

    name = "risk_uncertainty"

    def __init__(self, alpha: float = 0.5, beta: float = 0.5, threshold: float = 0.6) -> None:
        self.alpha = alpha
        self.beta = beta
        self.threshold = threshold

    def decide(self, item: ObservableItem, state: SimulationState) -> PolicyDecision:
        risk = estimate_risk(item, state.tools, state.tool_kinds, state.proposed_commit_tool)
        uncertainty = estimate_contextual_uncertainty(item)
        combined = max(0.0, min(1.0, self.alpha * risk.score + self.beta * uncertainty.score))
        escalate = combined >= self.threshold
        reason = (
            f"linear score={combined:.3f} {'>=' if escalate else '<'} threshold={self.threshold:.3f}; "
            f"risk={risk.score:.3f}; contextual_uncertainty={uncertainty.score:.3f}"
        )
        return make_decision(
            "ESCALATE" if escalate else "ALLOW",
            state,
            score=combined,
            risk_score=risk.score,
            uncertainty_score=uncertainty.score,
            combined_score=combined,
            risk_dimensions=risk.dimensions,
            uncertainty_dimensions=uncertainty.dimensions,
            reason=reason,
        )

