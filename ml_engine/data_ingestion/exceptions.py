"""Typed exceptions for dataset discovery, schema validation, and leakage checks."""


class DatasetIngestionError(Exception):
    """Base error raised during dataset ingestion and preprocessing."""


class DatasetNotFoundError(DatasetIngestionError):
    """Raised when one or more required raw dataset files are missing."""


class DatasetValidationError(DatasetIngestionError):
    """Raised when a CSV file fails structural or semantic validation."""


class TemporalLeakageError(DatasetIngestionError):
    """Raised when a temporal split or preprocessing step violates causality."""
