"""Typed contracts for sliding-window liquid cooling efficiency drift monitoring."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class DriftSeverity(str, Enum):
    """Categorical cooling efficiency drift level."""

    STABLE = "STABLE"
    ADVISORY = "ADVISORY"
    CRITICAL = "CRITICAL"


class DriftErrorCode(str, Enum):
    """Error codes for drift monitor configuration and evaluation."""

    ERR_INVALID_CONFIG = "ERR_INVALID_CONFIG"


class DriftError(ValueError):
    """Domain error raised by cooling drift monitor."""

    def __init__(self, code: DriftErrorCode, message: str) -> None:
        super().__init__(f"{code.value}: {message}")
        self.code = code
        self.message = message


@dataclass(frozen=True)
class DriftConfig:
    """Parameters governing sliding windows, histogram bins, and smoothing."""

    window_size: int = 48
    histogram_bins: int = 12
    smoothing_alpha: float = 0.5
    advisory_drift_threshold: float = 0.18
    critical_drift_threshold: float = 0.35
    min_samples_for_drift: int = 6

    def validate(self) -> None:
        if self.window_size < 4:
            raise DriftError(DriftErrorCode.ERR_INVALID_CONFIG, "window_size must be >= 4")
        if self.histogram_bins < 2:
            raise DriftError(DriftErrorCode.ERR_INVALID_CONFIG, "histogram_bins must be >= 2")
        if self.smoothing_alpha <= 0.0:
            raise DriftError(DriftErrorCode.ERR_INVALID_CONFIG, "smoothing_alpha must be > 0")
        if not (0.0 < self.advisory_drift_threshold < self.critical_drift_threshold <= 1.0):
            raise DriftError(
                DriftErrorCode.ERR_INVALID_CONFIG,
                "drift thresholds must satisfy 0 < advisory < critical <= 1",
            )


@dataclass(frozen=True)
class ChannelDriftSnapshot:
    """Distribution shift summary for one efficiency channel."""

    channel: str
    js_divergence: float
    psi: float
    mean_shift_sigma: float
    reference_count: int
    current_count: int
    is_constant_window: bool
    empty_bin_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "channel": self.channel,
            "js_divergence": round(self.js_divergence, 6),
            "psi": round(self.psi, 6),
            "mean_shift_sigma": round(self.mean_shift_sigma, 6),
            "reference_count": self.reference_count,
            "current_count": self.current_count,
            "is_constant_window": self.is_constant_window,
            "empty_bin_count": self.empty_bin_count,
        }


@dataclass(frozen=True)
class CoolingDriftReport:
    """Aggregated version-pinned efficiency drift report for a pod."""

    pod_id: str
    baseline_version: int
    overall_drift: float
    severity: DriftSeverity
    channels: dict[str, ChannelDriftSnapshot] = field(default_factory=dict)
    window_fill: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "pod_id": self.pod_id,
            "baseline_version": self.baseline_version,
            "overall_drift": round(self.overall_drift, 6),
            "severity": self.severity.value,
            "window_fill": self.window_fill,
            "channels": {k: v.to_dict() for k, v in self.channels.items()},
        }
