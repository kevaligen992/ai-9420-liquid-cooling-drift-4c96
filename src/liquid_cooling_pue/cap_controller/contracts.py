"""Typed contracts for rack power-cap and CDU throttling control decisions."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class CapAction(str, Enum):
    """Discrete power-cap and CDU isolation directives."""

    NOMINAL = "NOMINAL"
    ADVISORY = "ADVISORY"
    THROTTLE_RACK = "THROTTLE_RACK"
    ISOLATE_CDU = "ISOLATE_CDU"


class ControllerErrorCode(str, Enum):
    """Typed errors for power-cap arbitration."""

    ERR_STALE_BASELINE_VERSION = "ERR_STALE_BASELINE_VERSION"
    ERR_INVALID_CONFIG = "ERR_INVALID_CONFIG"


class ControllerError(RuntimeError):
    """Domain exception raised when control preconditions fail."""

    def __init__(self, code: ControllerErrorCode, message: str) -> None:
        super().__init__(f"{code.value}: {message}")
        self.code = code
        self.message = message


@dataclass(frozen=True)
class CapControllerConfig:
    """Power-cap limits, hysteresis margins, and escalation thresholds."""

    default_rack_cap_kw: float = 42.0
    throttle_reduction_ratio: float = 0.22
    isolate_reduction_ratio: float = 0.65
    hysteresis_margin: float = 0.06
    max_cdu_outlet_temp_c: float = 52.0
    advisory_score_threshold: float = 0.55
    throttle_score_threshold: float = 0.78
    isolate_score_threshold: float = 0.92

    def validate(self) -> None:
        if self.default_rack_cap_kw <= 0.0:
            raise ControllerError(
                ControllerErrorCode.ERR_INVALID_CONFIG,
                "default_rack_cap_kw must be > 0",
            )
        if not (0.0 < self.throttle_reduction_ratio < self.isolate_reduction_ratio < 1.0):
            raise ControllerError(
                ControllerErrorCode.ERR_INVALID_CONFIG,
                "reduction ratios must satisfy 0 < throttle < isolate < 1",
            )
        if not (0.0 <= self.hysteresis_margin < 0.25):
            raise ControllerError(
                ControllerErrorCode.ERR_INVALID_CONFIG,
                "hysteresis_margin must be in [0, 0.25)",
            )


@dataclass(frozen=True)
class CapDecision:
    """Version-pinned rack power-cap and CDU isolation decision."""

    idempotency_key: str
    pod_id: str
    rack_id: str
    baseline_version: int
    action: CapAction
    target_power_cap_kw: float
    previous_action: CapAction
    anomaly_score: float
    drift_score: float
    cdu_isolation_requested: bool
    quorum_met: bool
    reason: str
    evaluated_at: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "idempotency_key": self.idempotency_key,
            "pod_id": self.pod_id,
            "rack_id": self.rack_id,
            "baseline_version": self.baseline_version,
            "action": self.action.value,
            "target_power_cap_kw": round(self.target_power_cap_kw, 3),
            "previous_action": self.previous_action.value,
            "anomaly_score": round(self.anomaly_score, 6),
            "drift_score": round(self.drift_score, 6),
            "cdu_isolation_requested": self.cdu_isolation_requested,
            "quorum_met": self.quorum_met,
            "reason": self.reason,
            "evaluated_at": self.evaluated_at,
        }
