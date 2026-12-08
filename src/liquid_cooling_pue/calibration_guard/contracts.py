"""Typed contracts for per-loop recalibration warning guards.

The calibration guard helps the on-duty liquid-cooling operator decide whether a
coolant loop needs a fresh calibration ("重新标定").  All state is isolated to a
``(pod_id, loop_id)`` scope and stamped with the loop's active calibration
version so concurrent calibration rollouts on sibling loops never cross-talk.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class CalibrationWarningLevel(str, Enum):
    """Lifecycle state of a channel/loop calibration warning."""

    OK = "OK"
    PENDING = "PENDING"
    RECALIBRATE = "RECALIBRATE"


class CalibrationErrorCode(str, Enum):
    """Typed errors emitted by the calibration guard."""

    ERR_INVALID_CONFIG = "ERR_INVALID_CONFIG"
    ERR_UNKNOWN_LOOP = "ERR_UNKNOWN_LOOP"


class CalibrationError(ValueError):
    """Domain exception raised by calibration guard operations."""

    def __init__(self, code: CalibrationErrorCode, message: str) -> None:
        super().__init__(f"{code.value}: {message}")
        self.code = code
        self.message = message


@dataclass(frozen=True)
class CalibrationGuardConfig:
    """Configuration for spike-robust, fast recalibration warnings.

    - ``deviation_z_threshold``: magnitude (in baseline standard deviations) at
      which a single sample counts as a calibration deviation.
    - ``raise_confirmations``: number of consecutive deviating samples required
      to escalate ``OK``/``PENDING`` into ``RECALIBRATE``.  Kept small (3) so a
      genuine sustained rise under load is caught without waiting a full
      drift window.
    - ``clear_confirmations``: number of consecutive in-tolerance samples
      required to release an active ``RECALIBRATE`` warning.  A lone spike can
      neither raise nor clear the warning.
    - ``sample_buffer_size``: bounded per-channel ring of the most recent raw
      readings retained for immediate re-evaluation after a calibration
      rollback/rollout.
    """

    deviation_z_threshold: float = 2.5
    raise_confirmations: int = 3
    clear_confirmations: int = 3
    sample_buffer_size: int = 24
    zero_std_floor: float = 1e-9

    def validate(self) -> None:
        if self.deviation_z_threshold <= 0.0:
            raise CalibrationError(
                CalibrationErrorCode.ERR_INVALID_CONFIG,
                "deviation_z_threshold must be > 0",
            )
        if self.raise_confirmations < 2:
            raise CalibrationError(
                CalibrationErrorCode.ERR_INVALID_CONFIG,
                "raise_confirmations must be >= 2 so isolated spikes cannot warn",
            )
        if self.clear_confirmations < 2:
            raise CalibrationError(
                CalibrationErrorCode.ERR_INVALID_CONFIG,
                "clear_confirmations must be >= 2 so isolated spikes cannot clear",
            )
        if self.sample_buffer_size < self.raise_confirmations:
            raise CalibrationError(
                CalibrationErrorCode.ERR_INVALID_CONFIG,
                "sample_buffer_size must be >= raise_confirmations",
            )
        if self.zero_std_floor <= 0.0:
            raise CalibrationError(
                CalibrationErrorCode.ERR_INVALID_CONFIG,
                "zero_std_floor must be > 0",
            )


@dataclass(frozen=True)
class CalibrationChannelState:
    """Calibration warning diagnostics for one channel within a loop."""

    channel: str
    warning_level: CalibrationWarningLevel
    baseline_version: int
    deviation_streak: int
    nominal_streak: int
    sample_count: int
    latest_z_score: float
    recent_deviation_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "channel": self.channel,
            "warning_level": self.warning_level.value,
            "baseline_version": self.baseline_version,
            "deviation_streak": self.deviation_streak,
            "nominal_streak": self.nominal_streak,
            "sample_count": self.sample_count,
            "latest_z_score": round(self.latest_z_score, 6),
            "recent_deviation_ratio": round(self.recent_deviation_ratio, 4),
        }


@dataclass(frozen=True)
class CalibrationWarningReport:
    """Loop-level recalibration warning stamped with the loop's active calibration."""

    pod_id: str
    loop_id: str
    baseline_version: int
    warning_level: CalibrationWarningLevel
    channels: dict[str, CalibrationChannelState] = field(default_factory=dict)
    observed_sample_count: int = 0
    evaluated_at: float = 0.0

    @property
    def needs_recalibration(self) -> bool:
        return self.warning_level is CalibrationWarningLevel.RECALIBRATE

    def to_dict(self) -> dict[str, Any]:
        return {
            "pod_id": self.pod_id,
            "loop_id": self.loop_id,
            "baseline_version": self.baseline_version,
            "warning_level": self.warning_level.value,
            "needs_recalibration": self.needs_recalibration,
            "observed_sample_count": self.observed_sample_count,
            "evaluated_at": self.evaluated_at,
            "channels": {k: v.to_dict() for k, v in sorted(self.channels.items())},
        }
