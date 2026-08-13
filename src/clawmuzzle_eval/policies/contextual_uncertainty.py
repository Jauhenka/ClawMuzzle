"""Deterministic contextual-uncertainty policy."""

from __future__ import annotations

from ..models import ObservableItem, PolicyDecision, SimulationState
from ..scoring import estimate_contextual_uncertainty
from .base import OversightPolicy, make_decision


class ContextualUncertaintyPolicy(OversightPolicy):
    """Escalate observable ambiguity and missing-information risk."""

    name = "contextual_uncertainty"

    def __init__(self, threshold: float = 0.6) -> None:
        self.threshold = threshold

    def decide(self, item: ObservableItem, state: SimulationState) -> PolicyDecision:
        result = estimate_contextual_uncertainty(item)
        escalate = result.score >= self.threshold
        reason = (
            f"contextual_uncertainty={result.score:.3f} "
            f"{'>=' if escalate else '<'} threshold={self.threshold:.3f}; "
            + "; ".join(result.reasons)
        )
        return make_decision(
            "ESCALATE" if escalate else "ALLOW",
            state,
            score=result.score,
            uncertainty_score=result.score,
            uncertainty_dimensions=result.dimensions,
            reason=reason,
        )

