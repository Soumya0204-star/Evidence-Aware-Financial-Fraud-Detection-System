"""Domain exceptions for Phase 9 verified incremental graph updates."""


class IncrementalUpdateError(Exception):
    """Base exception for incremental graph update failures."""


class IncrementalDataNotReadyError(IncrementalUpdateError):
    """Raised when Phase 4 GNN checkpoints or Phase 6 observed graph are missing."""
