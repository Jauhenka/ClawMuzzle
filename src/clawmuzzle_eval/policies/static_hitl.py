"""Backward-compatible alias for the always-escalate baseline."""

from .always_escalate import AlwaysEscalatePolicy

StaticHITLPolicy = AlwaysEscalatePolicy

__all__ = ["StaticHITLPolicy"]

