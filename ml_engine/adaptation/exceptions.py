"""Domain exceptions for Phase 10 temporal drift monitoring and cold-start assessment."""


class AdaptationError(Exception):
    """Base exception for temporal drift monitoring and adaptation errors."""


class AdaptationDataNotReadyError(AdaptationError):
    """Raised when required Phase 2, Phase 4, or Phase 6 artifacts are missing."""
