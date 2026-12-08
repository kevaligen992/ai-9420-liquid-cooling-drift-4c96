"""Public exports for numerically stable streaming moments and covariance."""

from .contracts import (
    DEFAULT_COVARIANCE_PAIRS,
    CovarianceSnapshot,
    MomentsError,
    MomentsErrorCode,
    ScalarMomentSnapshot,
    VectorMomentSnapshot,
)
from .service import (
    MultivariateMomentEngine,
    ShiftedCovarianceAccumulator,
    ShiftedScalarAccumulator,
)

__all__ = [
    "DEFAULT_COVARIANCE_PAIRS",
    "CovarianceSnapshot",
    "MomentsError",
    "MomentsErrorCode",
    "MultivariateMomentEngine",
    "ScalarMomentSnapshot",
    "ShiftedCovarianceAccumulator",
    "ShiftedScalarAccumulator",
    "VectorMomentSnapshot",
]
