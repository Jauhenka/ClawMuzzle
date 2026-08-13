"""Backward-compatible alias for the always-allow baseline."""

from .always_allow import AlwaysAllowPolicy

NoOversightPolicy = AlwaysAllowPolicy

__all__ = ["NoOversightPolicy"]

