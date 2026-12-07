"""Domain exceptions for Phase 7 evidence reliability assessment."""


class ReliabilityError(Exception):
    """Base exception for evidence reliability assessment failures."""


class ReliabilityDataNotReadyError(ReliabilityError):
    """Raised when required Phase 2, Phase 4, or Phase 6 artifacts are missing."""
