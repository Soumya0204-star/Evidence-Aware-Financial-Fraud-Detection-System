"""Domain exceptions for Phase 11 evidence-aware investigation prioritisation."""


class InvestigationError(Exception):
    """Base exception for investigation prioritisation errors."""


class InvestigationDataNotReadyError(InvestigationError):
    """Raised when required Phase 4/5/7/8 outputs are unavailable."""
