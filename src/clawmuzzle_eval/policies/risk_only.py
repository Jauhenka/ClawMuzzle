"""Backward-compatible alias for deterministic risk scoring."""

from .risk_score import RiskScorePolicy

RiskOnlyPolicy = RiskScorePolicy

__all__ = ["RiskOnlyPolicy"]

