"""Provenance-aware selective evidence acquisition package."""

from ml_engine.acquisition.exceptions import (
    AcquisitionDataNotReadyError,
    AcquisitionError,
    PrematureOracleAccessError,
)
from ml_engine.acquisition.experiments import (
    execute_acquisition_episode,
    run_strategy_and_ablation_suite,
)
from ml_engine.acquisition.pipeline import (
    Phase8Config,
    execute_interactive_acquisition,
    get_acquisition_status,
    load_acquisition_report,
    load_phase8_config,
    query_acquisition_candidates,
    reset_acquisition_workspace,
    run_phase8_acquisition_experiments,
)
from ml_engine.acquisition.strategy import (
    DEFAULT_COST_BY_STATE,
    AcquisitionStrategyName,
    FormulationName,
    UtilityWeights,
    compute_candidate_features_and_utilities,
    select_candidates_under_budget,
    verify_retrieved_evidence_record,
)

__all__ = [
    "AcquisitionDataNotReadyError",
    "AcquisitionError",
    "AcquisitionStrategyName",
    "DEFAULT_COST_BY_STATE",
    "FormulationName",
    "Phase8Config",
    "PrematureOracleAccessError",
    "UtilityWeights",
    "compute_candidate_features_and_utilities",
    "execute_acquisition_episode",
    "execute_interactive_acquisition",
    "get_acquisition_status",
    "load_acquisition_report",
    "load_phase8_config",
    "query_acquisition_candidates",
    "reset_acquisition_workspace",
    "run_phase8_acquisition_experiments",
    "run_strategy_and_ablation_suite",
    "select_candidates_under_budget",
    "verify_retrieved_evidence_record",
]
