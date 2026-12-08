"""Typed contracts for flatline probe detection, quarantine, and robust fallbacks."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ProbeHealthStatus(str, Enum):
    """Operational health classification for a rack telemetry channel."""

    HEALTHY = "HEALTHY"
    SUSPECT_FLATLINE = "SUSPECT_FLATLINE"
    QUARANTINED_DEAD = "QUARANTINED_DEAD"


class DeadProbeErrorCode(str, Enum):
    """Error codes for dead-probe guard configuration and operations."""

    ERR_INVALID_CONFIG = "ERR_INVALID_CONFIG"


class DeadProbeError(ValueError):
    """Domain exception for dead-probe guard validation."""

    def __init__(self, code: DeadProbeErrorCode, message: str) -> None:
        super().__init__(f"{code.value}: {message}")
        self.code = code
        self.message = message


@dataclass(frozen=True)
class DeadProbeConfig:
    """Thresholds controlling flatline detection and healthy channel quorum."""

    min_window_samples: int = 6
    flatline_variance_epsilon: float = 1e-12
    max_consecutive_identical: int = 6
    min_healthy_channel_ratio: float = 0.5
    window_size: int = 24

    def validate(self) -> None:
        if self.min_window_samples < 2:
            raise DeadProbeError(
                DeadProbeErrorCode.ERR_INVALID_CONFIG,
                "min_window_samples must be >= 2",
            )
        if self.max_consecutive_identical < 2:
            raise DeadProbeError(
                DeadProbeErrorCode.ERR_INVALID_CONFIG,
                "max_consecutive_identical must be >= 2",
            )
        if not (0.0 < self.min_healthy_channel_ratio <= 1.0):
            raise DeadProbeError(
                DeadProbeErrorCode.ERR_INVALID_CONFIG,
                "min_healthy_channel_ratio must be in (0, 1]",
            )
        if self.window_size < self.min_window_samples:
            raise DeadProbeError(
                DeadProbeErrorCode.ERR_INVALID_CONFIG,
                "window_size must be >= min_window_samples",
            )


@dataclass(frozen=True)
class ProbeDiagnostic:
    """Detailed health diagnostic for a single rack probe channel."""

    pod_id: str
    rack_id: str
    channel: str
    status: ProbeHealthStatus
    consecutive_identical: int
    window_variance: float
    stuck_value: float | None
    fallback_estimate: float | None
    fallback_source: str
    baseline_version: int
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "pod_id": self.pod_id,
            "rack_id": self.rack_id,
            "channel": self.channel,
            "status": self.status.value,
            "consecutive_identical": self.consecutive_identical,
            "window_variance": self.window_variance,
            "stuck_value": self.stuck_value,
            "fallback_estimate": self.fallback_estimate,
            "fallback_source": self.fallback_source,
            "baseline_version": self.baseline_version,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class DeadProbeAssessment:
    """Frame-level dead-probe quarantine and fallback estimation result."""

    event_id: str
    pod_id: str
    rack_id: str
    loop_id: str
    baseline_version: int
    dead_channels: list[str] = field(default_factory=list)
    newly_quarantined: list[str] = field(default_factory=list)
    healthy_channels: list[str] = field(default_factory=list)
    healthy_ratio: float = 1.0
    quorum_met: bool = True
    fallback_values: dict[str, float] = field(default_factory=dict)
    diagnostics: dict[str, ProbeDiagnostic] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "pod_id": self.pod_id,
            "rack_id": self.rack_id,
            "loop_id": self.loop_id,
            "baseline_version": self.baseline_version,
            "dead_channels": list(self.dead_channels),
            "newly_quarantined": list(self.newly_quarantined),
            "healthy_channels": list(self.healthy_channels),
            "healthy_ratio": round(self.healthy_ratio, 4),
            "quorum_met": self.quorum_met,
            "fallback_values": {k: round(v, 6) for k, v in self.fallback_values.items()},
            "diagnostics": {k: v.to_dict() for k, v in self.diagnostics.items()},
        }
