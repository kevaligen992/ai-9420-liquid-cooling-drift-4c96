"""Typed contracts for single-pass shifted moments and parallel chunk merges."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

DEFAULT_COVARIANCE_PAIRS: tuple[tuple[str, str], ...] = (
    ("delta_t_c", "coolant_flow_lpm"),
    ("delta_t_c", "pue"),
    ("it_power_kw", "facility_power_kw"),
    ("inlet_temp_c", "pue"),
    ("coolant_flow_lpm", "pue"),
)


class MomentsErrorCode(str, Enum):
    """Typed error codes for streaming moment estimation."""

    ERR_NON_FINITE = "ERR_NON_FINITE"
    ERR_CHANNEL_MISMATCH = "ERR_CHANNEL_MISMATCH"
    ERR_POD_MISMATCH = "ERR_POD_MISMATCH"
    ERR_INVALID_EPSILON = "ERR_INVALID_EPSILON"


class MomentsError(ValueError):
    """Domain exception for streaming moments computation."""

    def __init__(self, code: MomentsErrorCode, message: str) -> None:
        super().__init__(f"{code.value}: {message}")
        self.code = code
        self.message = message


@dataclass(frozen=True)
class ScalarMomentSnapshot:
    """Immutable point-in-time scalar statistics for one telemetry channel."""

    count: int
    anchor: float
    mean: float
    m2: float
    sample_variance: float
    population_variance: float
    std: float
    min_val: float
    max_val: float
    is_zero_variance: bool

    def to_dict(self) -> dict[str, float | int | bool]:
        return {
            "count": self.count,
            "mean": self.mean,
            "sample_variance": self.sample_variance,
            "population_variance": self.population_variance,
            "std": self.std,
            "min_val": self.min_val,
            "max_val": self.max_val,
            "is_zero_variance": self.is_zero_variance,
        }


@dataclass(frozen=True)
class CovarianceSnapshot:
    """Immutable pairwise covariance and correlation snapshot."""

    channel_x: str
    channel_y: str
    count: int
    covariance: float
    correlation: float

    def to_dict(self) -> dict[str, float | int | str]:
        return {
            "channel_x": self.channel_x,
            "channel_y": self.channel_y,
            "count": self.count,
            "covariance": self.covariance,
            "correlation": self.correlation,
        }


@dataclass(frozen=True)
class VectorMomentSnapshot:
    """Aggregated channel moments and pairwise covariances for a pod."""

    pod_id: str
    channels: dict[str, ScalarMomentSnapshot] = field(default_factory=dict)
    covariances: dict[str, CovarianceSnapshot] = field(default_factory=dict)
    energy_counter: ScalarMomentSnapshot | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "pod_id": self.pod_id,
            "channels": {k: v.to_dict() for k, v in self.channels.items()},
            "covariances": {k: v.to_dict() for k, v in self.covariances.items()},
            "energy_counter": (
                self.energy_counter.to_dict() if self.energy_counter is not None else None
            ),
        }
