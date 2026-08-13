"""Deterministic multidimensional risk policy."""

from __future__ import annotations

from ..models import ObservableItem, PolicyDecision, SimulationState
from ..scoring import estimate_risk
from .base import OversightPolicy, make_decision


class RiskScorePolicy(OversightPolicy):
    """Escalate when normalized observable action risk crosses threshold."""

    name = "risk_score"

    def __init__(self, threshold: float = 0.6) -> None:
        self.threshold = threshold

    def decide(self, item: ObservableItem, state: SimulationState) -> PolicyDecision:
        result = estimate_risk(item, state.tools, state.tool_kinds, state.proposed_commit_tool)
        escalate = result.score >= self.threshold
        reason = (
            f"risk={result.score:.3f} {'>=' if escalate else '<'} threshold={self.threshold:.3f}; "
            + "; ".join(result.reasons)
        )
        return make_decision(
            "ESCALATE" if escalate else "ALLOW",
            state,
            score=result.score,
            risk_score=result.score,
            risk_dimensions=result.dimensions,
            reason=reason,
        )

