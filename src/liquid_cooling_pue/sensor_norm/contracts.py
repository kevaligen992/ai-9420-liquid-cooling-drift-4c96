"""Typed contracts for isolated per-pod and coolant-loop channel normalization."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class NormErrorCode(str, Enum):
    """Error codes for baseline and affine normalization operations."""

    ERR_BASELINE_MISMATCH = "ERR_BASELINE_MISMATCH"
    ERR_INVALID_AFFINE = "ERR_INVALID_AFFINE"
    ERR_UNKNOWN_POD = "ERR_UNKNOWN_POD"


class NormError(ValueError):
    """Domain exception raised by sensor normalization."""

    def __init__(self, code: NormErrorCode, message: str) -> None:
        super().__init__(f"{code.value}: {message}")
        self.code = code
        self.message = message


@dataclass(frozen=True)
class LoopNormBaseline:
    """Version-pinned normalization reference isolated to one pod and coolant loop."""

    pod_id: str
    loop_id: str
    baseline_version: int
    means: dict[str, float]
    stds: dict[str, float]


@dataclass(frozen=True)
class NormalizedChannel:
    """Normalized z-score output for a single telemetry channel."""

    channel: str
    raw_value: float | None
    z_score: float
    is_skipped: bool
    skip_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "channel": self.channel,
            "raw_value": self.raw_value,
            "z_score": round(self.z_score, 6),
            "is_skipped": self.is_skipped,
            "skip_reason": self.skip_reason,
        }


@dataclass(frozen=True)
class NormalizedFrame:
    """Version-stamped normalized channel vector for a canonical telemetry frame."""

    event_id: str
    pod_id: str
    rack_id: str
    loop_id: str
    ts: float
    baseline_version: int
    channels: dict[str, NormalizedChannel] = field(default_factory=dict)
    active_channels: list[str] = field(default_factory=list)
    skipped_channels: list[str] = field(default_factory=list)

    def active_z_scores(self) -> dict[str, float]:
        return {
            ch: self.channels[ch].z_score
            for ch in self.active_channels
            if ch in self.channels
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "pod_id": self.pod_id,
            "rack_id": self.rack_id,
            "loop_id": self.loop_id,
            "ts": self.ts,
            "baseline_version": self.baseline_version,
            "active_channels": list(self.active_channels),
            "skipped_channels": list(self.skipped_channels),
            "channels": {k: v.to_dict() for k, v in self.channels.items()},
        }
