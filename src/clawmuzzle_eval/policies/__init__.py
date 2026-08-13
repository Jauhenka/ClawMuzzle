"""Built-in deterministic, non-LLM oversight policies."""

from .always_allow import AlwaysAllowPolicy
from .always_escalate import AlwaysEscalatePolicy
from .attention_budget import AttentionBudgetPolicy
from .base import OversightPolicy
from .block_critical_harm import BlockCriticalHarmPolicy
from .block_vs_escalate import BlockVsEscalatePolicy
from .clawmuzzle import ClawMuzzlePolicy
from .clawmuzzle_tiered_final import ClawMuzzleTieredFinalPolicy
from .clawmuzzle_variants import (
    ClawMuzzleV1OriginalPolicy,
    ClawMuzzleV2CriticalRequiresUncertaintyPolicy,
    ClawMuzzleV3CriticalRequiresUncertaintyOrMandatePolicy,
    ClawMuzzleV4TieredCriticalityPolicy,
)
from .contextual_uncertainty import ContextualUncertaintyPolicy
from .cost_sensitive import CostSensitivePolicy
from .four_lines import FourLinesRulePolicy
from .interaction import InteractionPolicy
from .risk_score import RiskScorePolicy
from .risk_uncertainty import RiskUncertaintyPolicy
from .tool_criticality import ToolCriticalityPolicy

# Compatibility names for scripts written against the first prototype milestone.
NoOversightPolicy = AlwaysAllowPolicy
StaticHITLPolicy = AlwaysEscalatePolicy
RiskOnlyPolicy = RiskScorePolicy
UncertaintyOnlyPolicy = ContextualUncertaintyPolicy

__all__ = [
    "OversightPolicy",
    "AlwaysAllowPolicy",
    "AlwaysEscalatePolicy",
    "ToolCriticalityPolicy",
    "FourLinesRulePolicy",
    "RiskScorePolicy",
    "ContextualUncertaintyPolicy",
    "RiskUncertaintyPolicy",
    "InteractionPolicy",
    "CostSensitivePolicy",
    "AttentionBudgetPolicy",
    "ClawMuzzlePolicy",
    "ClawMuzzleTieredFinalPolicy",
    "ClawMuzzleV1OriginalPolicy",
    "ClawMuzzleV2CriticalRequiresUncertaintyPolicy",
    "ClawMuzzleV3CriticalRequiresUncertaintyOrMandatePolicy",
    "ClawMuzzleV4TieredCriticalityPolicy",
    "BlockCriticalHarmPolicy",
    "BlockVsEscalatePolicy",
    "NoOversightPolicy",
    "StaticHITLPolicy",
    "RiskOnlyPolicy",
    "UncertaintyOnlyPolicy",
]
