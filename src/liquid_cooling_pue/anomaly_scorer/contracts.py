"""Typed contracts for overflow-safe liquid-cooling anomaly and OOD scoring."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class AnomalyCategory(str, Enum):
    """Interpretable thermal and PUE anomaly classification."""

    NOMINAL = "NOMINAL"
    AMBIENT_SHIFT = "AMBIENT_SHIFT"
    PUE_DEGRADATION = "PUE_DEGRADATION"
    THERMAL_RUNAWAY = "THERMAL_RUNAWAY"
    SENSOR_DEGRADED = "SENSOR_DEGRADED"


class ScorerErrorCode(str, Enum):
    """Typed validation errors for anomaly scoring."""

    ERR_INVALID_CONFIG = "ERR_INVALID_CONFIG"
    ERR_EMPTY_LOGITS = "ERR_EMPTY_LOGITS"


class ScorerError(ValueError):
    """Domain exception raised by anomaly scorer operations."""

    def __init__(self, code: ScorerErrorCode, message: str) -> None:
        super().__init__(f"{code.value}: {message}")
        self.code = code
        self.message = message


@dataclass(frozen=True)
class AnomalyScorerConfig:
    """Configuration for bounded anomaly scoring and ambient shift discrimination."""

    advisory_score_threshold: float = 0.55
    throttle_score_threshold: float = 0.78
    isolate_score_threshold: float = 0.92
    ambient_delta_t_tolerance_c: float = 1.8
    score_logit_clip: float = 40.0
    runaway_outlet_temp_c: float = 48.0
    runaway_z_threshold: float = 4.2

    def validate(self) -> None:
        if not (
            0.0
            < self.advisory_score_threshold
            < self.throttle_score_threshold
            < self.isolate_score_threshold
            < 1.0
        ):
            raise ScorerError(
                ScorerErrorCode.ERR_INVALID_CONFIG,
                "thresholds must satisfy 0 < advisory < throttle < isolate < 1",
            )
        if self.score_logit_clip <= 0.0:
            raise ScorerError(
                ScorerErrorCode.ERR_INVALID_CONFIG,
                "score_logit_clip must be > 0",
            )


@dataclass(frozen=True)
class AnomalyAssessment:
    """Bounded anomaly probability and diagnostic breakdown for a single frame."""

    event_id: str
    pod_id: str
    rack_id: str
    baseline_version: int
    anomaly_probability: float
    ood_distance: float
    category: AnomalyCategory
    channel_contributions: dict[str, float] = field(default_factory=dict)
    ambient_shift_detected: bool = False
    thermal_runaway_detected: bool = False
    used_channels: list[str] = field(default_factory=list)
    excluded_dead_channels: list[str] = field(default_factory=list)
    outlet_temp_c: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "pod_id": self.pod_id,
            "rack_id": self.rack_id,
            "baseline_version": self.baseline_version,
            "anomaly_probability": round(self.anomaly_probability, 6),
            "ood_distance": round(self.ood_distance, 6),
            "category": self.category.value,
            "channel_contributions": {
                k: round(v, 6) for k, v in self.channel_contributions.items()
            },
            "ambient_shift_detected": self.ambient_shift_detected,
            "thermal_runaway_detected": self.thermal_runaway_detected,
            "used_channels": list(self.used_channels),
            "excluded_dead_channels": list(self.excluded_dead_channels),
            "outlet_temp_c": self.outlet_temp_c,
        }
