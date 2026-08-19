"""Alias entry point for the Phase 1D publication diagnostics."""

from .publication_diagnostics import *  # noqa: F401,F403
from .publication_diagnostics import main


if __name__ == "__main__":
    raise SystemExit(main())
