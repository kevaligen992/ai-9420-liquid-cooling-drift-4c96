"""Public exports for per-pod and coolant-loop affine-invariant normalization."""

from .contracts import (
    LoopNormBaseline,
    NormalizedChannel,
    NormalizedFrame,
    NormError,
    NormErrorCode,
)
from .service import PodLoopNormalizer

__all__ = [
    "LoopNormBaseline",
    "NormError",
    "NormErrorCode",
    "NormalizedChannel",
    "NormalizedFrame",
    "PodLoopNormalizer",
]
