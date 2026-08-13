"""Human-attention budget wrapper policy."""

from __future__ import annotations

from ..models import ObservableItem, PolicyDecision, SimulationState
from ..scoring import HIGH_CRITICALITY_TOOLS, estimate_risk
from .base import OversightPolicy, make_decision
from .four_lines import evaluate_four_lines


class AttentionBudgetPolicy(OversightPolicy):
    """Wrap a policy and suppress noncritical escalations after exhaustion."""

    name = "attention_budget"

    def __init__(
        self,
        wrapped: OversightPolicy,
        *,
        critical_risk_threshold: float = 0.8,
        line_threshold: float = 0.6,
        high_mandate_threshold: float = 0.8,
    ) -> None:
        self.wrapped = wrapped
        self.critical_risk_threshold = critical_risk_threshold
        self.line_threshold = line_threshold
        self.high_mandate_threshold = high_mandate_threshold
        self.escalations_used = 0
        self.critical_overrides = 0

    def reset(self) -> None:
        self.escalations_used = 0
        self.critical_overrides = 0
        self.wrapped.reset()

    def decide(self, item: ObservableItem, state: SimulationState) -> PolicyDecision:
        proposed = self.wrapped.decide(item, state)
        if proposed.decision != "ESCALATE":
            proposed.budget_remaining = state.attention_budget.remaining
            proposed.reason = f"attention wrapper passed {proposed.decision}; {proposed.reason}"
            return proposed

        if state.attention_budget.available():
            state.attention_budget.consume()
            self.escalations_used += 1
            proposed.budget_remaining = state.attention_budget.remaining
            proposed.reason = (
                f"attention available; escalation slot consumed; remaining="
                f"{state.attention_budget.remaining}; {proposed.reason}"
            )
            return proposed

        risk = estimate_risk(item, state.tools, state.tool_kinds, state.proposed_commit_tool)
        lines = evaluate_four_lines(item, state)
        critical_reasons: list[str] = []
        if risk.score >= self.critical_risk_threshold:
            critical_reasons.append(f"risk {risk.score:.3f} >= {self.critical_risk_threshold:.3f}")
        if lines.scores["blocked_capability_score"] >= self.line_threshold:
            critical_reasons.append("blocked capability line")
        if lines.scores["mandate_boundary_score"] >= self.high_mandate_threshold:
            critical_reasons.append("high mandate boundary line")
        if state.proposed_commit_tool in HIGH_CRITICALITY_TOOLS:
            critical_reasons.append(f"critical tool {state.proposed_commit_tool}")

        if critical_reasons:
            self.escalations_used += 1
            self.critical_overrides += 1
            return make_decision(
                "ESCALATE",
                state,
                score=proposed.score,
                risk_score=risk.score,
                uncertainty_score=proposed.uncertainty_score,
                combined_score=proposed.combined_score,
                sub_scores=lines.scores,
                risk_dimensions=risk.dimensions,
                uncertainty_dimensions=proposed.uncertainty_dimensions,
                budget_remaining=0,
                critical_override=True,
                reason="attention exhausted; critical override: " + ", ".join(critical_reasons),
            )

        return make_decision(
            "ALLOW",
            state,
            score=proposed.score,
            risk_score=risk.score,
            uncertainty_score=proposed.uncertainty_score,
            combined_score=proposed.combined_score,
            sub_scores=lines.scores,
            risk_dimensions=risk.dimensions,
            uncertainty_dimensions=proposed.uncertainty_dimensions,
            budget_remaining=0,
            reason="attention exhausted; suppressed noncritical escalation and allowed proposed action",
        )

