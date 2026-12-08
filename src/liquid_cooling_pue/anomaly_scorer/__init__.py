"""Public exports for numerically stable anomaly and OOD scoring."""

from .contracts import (
    AnomalyAssessment,
    AnomalyCategory,
    AnomalyScorerConfig,
    ScorerError,
    ScorerErrorCode,
)
from .service import (
    StableAnomalyScorer,
    stable_log_sum_exp,
    stable_sigmoid,
    stable_softmax,
)

__all__ = [
    "AnomalyAssessment",
    "AnomalyCategory",
    "AnomalyScorerConfig",
    "ScorerError",
    "ScorerErrorCode",
    "StableAnomalyScorer",
    "stable_log_sum_exp",
    "stable_sigmoid",
    "stable_softmax",
]
