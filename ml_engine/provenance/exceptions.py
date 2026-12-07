"""Typed exceptions for Phase 6 partial observability and provenance engine."""


class ProvenanceError(Exception):
    """Base error raised during provenance simulation or observability checks."""


class ProvenanceDataNotReadyError(ProvenanceError):
    """Raised when Phase 2 graphs or Phase 4 checkpoints are unavailable."""


class ReferenceLeakageError(ProvenanceError):
    """Raised if hidden reference edges leak into an observed inference graph."""
