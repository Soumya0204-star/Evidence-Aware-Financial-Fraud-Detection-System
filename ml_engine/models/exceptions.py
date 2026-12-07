"""Typed exceptions for Phase 3 baseline model training and inference."""


class ModelPipelineError(Exception):
    """Base error raised during baseline training, evaluation, or inference."""


class BaselineDataNotReadyError(ModelPipelineError):
    """Raised when Phase 1 clean transactions are unavailable for training."""


class BaselineNotTrainedError(ModelPipelineError):
    """Raised when inference or evaluation is requested before training."""
