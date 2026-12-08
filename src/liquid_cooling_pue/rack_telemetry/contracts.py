"""Typed contracts for rack and CDU telemetry harmonization and ingestion."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

CANONICAL_CHANNELS: tuple[str, ...] = (
    "inlet_temp_c",
    "outlet_temp_c",
    "delta_t_c",
    "coolant_flow_lpm",
    "it_power_kw",
    "facility_power_kw",
    "pue",
)


class ChannelQuality(str, Enum):
    """Explicit channel measurement state."""

    VALID = "VALID"
    MISSING = "MISSING"
    ZERO_LOAD = "ZERO_LOAD"
    PROBE_STUCK = "PROBE_STUCK"


class TelemetryErrorCode(str, Enum):
    """Typed ingestion validation error codes."""

    ERR_INVALID_UNIT = "ERR_INVALID_UNIT"
    ERR_INVALID_FRAME = "ERR_INVALID_FRAME"
    ERR_LATE_FRAME = "ERR_LATE_FRAME"
    ERR_DUPLICATE_FRAME = "ERR_DUPLICATE_FRAME"


class TelemetryError(ValueError):
    """Domain error raised when a raw telemetry frame violates contract rules."""

    def __init__(self, code: TelemetryErrorCode, message: str) -> None:
        super().__init__(f"{code.value}: {message}")
        self.code = code
        self.message = message


@dataclass(frozen=True)
class RawTelemetryFrame:
    """Inbound rack/CDU telemetry payload prior to unit harmonization."""

    event_id: str
    pod_id: str
    rack_id: str
    loop_id: str
    ts: float
    inlet_temp: float | None = None
    outlet_temp: float | None = None
    temp_unit: str = "C"
    coolant_flow: float | None = None
    flow_unit: str = "L/min"
    it_power: float | None = None
    facility_power: float | None = None
    power_unit: str = "kW"
    cumulative_energy_kwh: float | None = None
    probe_flags: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> RawTelemetryFrame:
        """Build a RawTelemetryFrame from an untrusted JSON mapping."""
        required = ("event_id", "pod_id", "rack_id", "ts")
        for key in required:
            if key not in payload or payload[key] is None or payload[key] == "":
                raise TelemetryError(
                    TelemetryErrorCode.ERR_INVALID_FRAME,
                    f"missing required telemetry field '{key}'",
                )
        try:
            ts_val = float(payload["ts"])
        except (TypeError, ValueError) as exc:
            raise TelemetryError(
                TelemetryErrorCode.ERR_INVALID_FRAME,
                f"invalid timestamp: {payload['ts']!r}",
            ) from exc
        raw_flags = payload.get("probe_flags") or {}
        if not isinstance(raw_flags, dict):
            raise TelemetryError(
                TelemetryErrorCode.ERR_INVALID_FRAME,
                "probe_flags must be a mapping",
            )
        return cls(
            event_id=str(payload["event_id"]),
            pod_id=str(payload["pod_id"]),
            rack_id=str(payload["rack_id"]),
            loop_id=str(payload.get("loop_id") or "default-loop"),
            ts=ts_val,
            inlet_temp=_opt_float(payload.get("inlet_temp")),
            outlet_temp=_opt_float(payload.get("outlet_temp")),
            temp_unit=str(payload.get("temp_unit") or "C"),
            coolant_flow=_opt_float(payload.get("coolant_flow")),
            flow_unit=str(payload.get("flow_unit") or "L/min"),
            it_power=_opt_float(payload.get("it_power")),
            facility_power=_opt_float(payload.get("facility_power")),
            power_unit=str(payload.get("power_unit") or "kW"),
            cumulative_energy_kwh=_opt_float(payload.get("cumulative_energy_kwh")),
            probe_flags={str(k): str(v).upper() for k, v in raw_flags.items()},
        )


def _opt_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise TelemetryError(
            TelemetryErrorCode.ERR_INVALID_FRAME,
            f"expected numeric value or null, got {value!r}",
        ) from exc


@dataclass(frozen=True)
class ChannelReading:
    """Single harmonized channel reading with quality classification."""

    value: float | None
    quality: ChannelQuality
    source_unit: str


@dataclass(frozen=True)
class CanonicalTelemetryFrame:
    """Harmonized telemetry frame ready for downstream moment and anomaly engines."""

    event_id: str
    pod_id: str
    rack_id: str
    loop_id: str
    ts: float
    channels: dict[str, ChannelReading]
    cumulative_energy_kwh: float | None
    energy_quality: ChannelQuality

    def valid_numeric_values(self) -> dict[str, float]:
        """Return only VALID finite numeric channel values (excluding stuck/missing)."""
        out: dict[str, float] = {}
        for name, reading in self.channels.items():
            if reading.quality is ChannelQuality.VALID and reading.value is not None:
                out[name] = reading.value
        return out

    def stuck_channels(self) -> list[str]:
        """Return channel names explicitly flagged as PROBE_STUCK."""
        return [
            name
            for name, reading in self.channels.items()
            if reading.quality is ChannelQuality.PROBE_STUCK
        ]


@dataclass(frozen=True)
class IngestConfig:
    """Configuration bounds for out-of-order buffering and deduplication."""

    reorder_window_size: int = 64
    max_lateness_sec: float = 300.0
    dedup_cache_size: int = 2048

    def validate(self) -> None:
        if self.reorder_window_size < 1:
            raise TelemetryError(
                TelemetryErrorCode.ERR_INVALID_FRAME,
                "reorder_window_size must be >= 1",
            )
        if self.max_lateness_sec < 0.0:
            raise TelemetryError(
                TelemetryErrorCode.ERR_INVALID_FRAME,
                "max_lateness_sec must be >= 0",
            )
        if self.dedup_cache_size < 1:
            raise TelemetryError(
                TelemetryErrorCode.ERR_INVALID_FRAME,
                "dedup_cache_size must be >= 1",
            )


@dataclass
class IngestBatchResult:
    """Outcome summary for an ingested batch of telemetry frames."""

    accepted: list[CanonicalTelemetryFrame] = field(default_factory=list)
    duplicates: list[str] = field(default_factory=list)
    dropped_late: list[str] = field(default_factory=list)
    buffered_count: int = 0
    watermark_ts: float = 0.0
