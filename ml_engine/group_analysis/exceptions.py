"""Typed exceptions for Phase 5 suspicious group and fraud-ring analysis."""


class GroupAnalysisError(Exception):
    """Base error raised during suspicious group extraction or inspection."""


class GroupDataNotReadyError(GroupAnalysisError):
    """Raised when Phase 2 graph or Phase 4 GNN predictions are unavailable."""
