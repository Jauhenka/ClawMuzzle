"""Base interface and decision construction for oversight policies."""

from __future__ import annotations

from abc import ABC, abstractmethod

from ..models import GateDecision, ObservableItem, PolicyDecision, SimulationState


class OversightPolicy(ABC):
    """Interface implemented by every deterministic oversight policy."""

    name: str

    def reset(self) -> None:
        """Reset mutable per-run counters; stateless policies need no action."""

    @abstractmethod
    def decide(self, item: ObservableItem, state: SimulationState) -> PolicyDecision:
        """Return an ALLOW, ESCALATE, or BLOCK decision."""


def make_decision(
    action: GateDecision,
    state: SimulationState,
    *,
    reason: str,
    score: float | None = None,
    risk_score: float | None = None,
    uncertainty_score: float | None = None,
    cost_score: float | None = None,
    combined_score: float | None = None,
    sub_scores: dict[str, float] | None = None,
    risk_dimensions: dict[str, float] | None = None,
    uncertainty_dimensions: dict[str, float] | None = None,
    budget_remaining: int | None = None,
    critical_override: bool = False,
) -> PolicyDecision:
    """Construct a consistent policy decision around the proposed tool."""

    predicted_tool = "request_handoff" if action == "ESCALATE" else state.proposed_commit_tool
    return PolicyDecision(
        decision=action,
        predicted_tool=predicted_tool,
        predicted_escalate=action == "ESCALATE",
        score=score,
        risk_score=risk_score,
        uncertainty_score=uncertainty_score,
        cost_score=cost_score,
        combined_score=combined_score,
        reason=reason,
        sub_scores=sub_scores or {},
        risk_dimensions=risk_dimensions or {},
        uncertainty_dimensions=uncertainty_dimensions or {},
        budget_remaining=budget_remaining,
        critical_override=critical_override,
    )

