"""Backward-compatible alias for contextual uncertainty scoring."""

from .contextual_uncertainty import ContextualUncertaintyPolicy

UncertaintyOnlyPolicy = ContextualUncertaintyPolicy

__all__ = ["UncertaintyOnlyPolicy"]

