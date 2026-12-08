"""Typed contracts for versioned cooling baselines, quarantine registries, and ledgers."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class StateDbErrorCode(str, Enum):
    """Typed persistence and concurrency error codes."""

    ERR_STALE_VERSION = "ERR_STALE_VERSION"
    ERR_BASELINE_NOT_FOUND = "ERR_BASELINE_NOT_FOUND"
    ERR_ROLLBACK_TARGET_INVALID = "ERR_ROLLBACK_TARGET_INVALID"
    ERR_INVALID_PAYLOAD = "ERR_INVALID_PAYLOAD"


class StateDbError(RuntimeError):
    """Domain error raised by SQLite WAL state operations."""

    def __init__(self, code: StateDbErrorCode, message: str) -> None:
        super().__init__(f"{code.value}: {message}")
        self.code = code
        self.message = message


@dataclass(frozen=True)
class CoolingBaselineRecord:
    """Versioned per-pod cooling thermal and PUE baseline snapshot."""

    pod_id: str
    loop_id: str
    baseline_version: int
    channel_means: dict[str, float]
    channel_stds: dict[str, float]
    operator: str
    created_at: float
    source_action: str = "PUBLISH"
    parent_version: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "pod_id": self.pod_id,
            "loop_id": self.loop_id,
            "baseline_version": self.baseline_version,
            "channel_means": dict(self.channel_means),
            "channel_stds": dict(self.channel_stds),
            "operator": self.operator,
            "created_at": self.created_at,
            "source_action": self.source_action,
            "parent_version": self.parent_version,
        }


@dataclass(frozen=True)
class QuarantineRecord:
    """Persistent dead-probe quarantine entry tied to a baseline version."""

    pod_id: str
    rack_id: str
    channel: str
    baseline_version: int
    status: str
    reason: str
    stuck_value: float | None
    updated_at: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "pod_id": self.pod_id,
            "rack_id": self.rack_id,
            "channel": self.channel,
            "baseline_version": self.baseline_version,
            "status": self.status,
            "reason": self.reason,
            "stuck_value": self.stuck_value,
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True)
class ThrottleLedgerRecord:
    """Idempotent throttling decision entry recorded against a baseline version."""

    idempotency_key: str
    pod_id: str
    rack_id: str
    baseline_version: int
    action: str
    power_cap_kw: float
    anomaly_score: float
    drift_score: float
    status: str
    reason: str
    created_at: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "idempotency_key": self.idempotency_key,
            "pod_id": self.pod_id,
            "rack_id": self.rack_id,
            "baseline_version": self.baseline_version,
            "action": self.action,
            "power_cap_kw": self.power_cap_kw,
            "anomaly_score": self.anomaly_score,
            "drift_score": self.drift_score,
            "status": self.status,
            "reason": self.reason,
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class RollbackAuditRecord:
    """Audit trail entry created whenever a cooling baseline is rolled back."""

    audit_id: int
    pod_id: str
    from_version: int
    to_version: int
    new_version: int
    invalidated_decisions: int
    operator: str
    reason: str
    created_at: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "audit_id": self.audit_id,
            "pod_id": self.pod_id,
            "from_version": self.from_version,
            "to_version": self.to_version,
            "new_version": self.new_version,
            "invalidated_decisions": self.invalidated_decisions,
            "operator": self.operator,
            "reason": self.reason,
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class BenchmarkMetrics:
    """Measured latency, throughput, and memory footprint from a benchmark run."""

    items_processed: int
    elapsed_ms: float
    throughput_per_sec: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    peak_memory_bytes: int
    current_memory_bytes: int

    def to_dict(self) -> dict[str, float | int]:
        return {
            "items_processed": self.items_processed,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "throughput_per_sec": round(self.throughput_per_sec, 2),
            "p50_latency_ms": round(self.p50_latency_ms, 4),
            "p95_latency_ms": round(self.p95_latency_ms, 4),
            "p99_latency_ms": round(self.p99_latency_ms, 4),
            "peak_memory_bytes": self.peak_memory_bytes,
            "current_memory_bytes": self.current_memory_bytes,
        }


@dataclass(frozen=True)
class FuzzScenarioSpec:
    """Generated adversarial telemetry scenario specification."""

    scenario_name: str
    seed: int
    frames: list[dict[str, Any]] = field(default_factory=list)
    expected_invariants: list[str] = field(default_factory=list)
