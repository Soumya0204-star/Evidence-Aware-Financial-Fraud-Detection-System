"""Modular ML and temporal graph engine for the Evidence-Aware Financial Fraud Detection System.

Phase 0 establishes the package boundaries only. Dataset ingestion, graph
construction, provenance tracking, GNN models, reliability assessment, and
selective evidence acquisition are implemented in subsequent phases.
"""

__version__ = "0.1.0"

PLANNED_SUBMODULES = (
    "data_ingestion",
    "graph_builder",
    "models",
    "group_analysis",
    "provenance",
    "reliability",
    "acquisition",
    "incremental_update",
    "adaptation",
    "investigations",
    "evaluation",
)


def get_engine_metadata() -> dict[str, object]:
    """Return non-fabricated runtime metadata for the ML engine boundary."""
    return {
        "package": "ml_engine",
        "version": __version__,
        "phase": "phase_12_integrated",
        "models_initialized": False,
        "submodules": list(PLANNED_SUBMODULES),
    }

