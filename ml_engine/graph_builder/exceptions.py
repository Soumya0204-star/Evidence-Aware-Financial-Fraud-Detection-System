"""Typed exceptions for Phase 2 temporal transaction graph construction."""


class GraphConstructionError(Exception):
    """Base error raised during graph construction or inspection."""


class TemporalGraphLeakageError(GraphConstructionError):
    """Raised when a future node or edge leaks into an earlier temporal snapshot."""


class GraphNotBuiltError(GraphConstructionError):
    """Raised when graph queries are attempted before Phase 2 artifacts exist."""
