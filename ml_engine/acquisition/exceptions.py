"""Domain exceptions for Phase 8 provenance-aware selective evidence acquisition."""


class AcquisitionError(Exception):
    """Base exception for evidence acquisition failures."""


class AcquisitionDataNotReadyError(AcquisitionError):
    """Raised when required Phase 4, Phase 6, or Phase 7 artifacts are missing."""


class PrematureOracleAccessError(AcquisitionError):
    """Raised if candidate selection attempts to read hidden reference graph attributes."""
