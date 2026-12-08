"""SQLite WAL state store, benchmark harness, and adversarial workload generator."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import sqlite3
import threading
import time
import tracemalloc
from typing import Any, Callable, Iterable

from .contracts import (
    BenchmarkMetrics,
    CoolingBaselineRecord,
    FuzzScenarioSpec,
    QuarantineRecord,
    RollbackAuditRecord,
    StateDbError,
    StateDbErrorCode,
    ThrottleLedgerRecord,
)


class CoolingStateStore:
    """SQLite WAL store for versioned baselines, dead probes, and throttle ledger."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._initialize_schema()

    def _initialize_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS cooling_baselines (
                    pod_id TEXT NOT NULL,
                    baseline_version INTEGER NOT NULL,
                    loop_id TEXT NOT NULL,
                    channel_means_json TEXT NOT NULL,
                    channel_stds_json TEXT NOT NULL,
                    operator TEXT NOT NULL,
                    source_action TEXT NOT NULL,
                    parent_version INTEGER,
                    created_at REAL NOT NULL,
                    PRIMARY KEY (pod_id, baseline_version)
                );

                CREATE TABLE IF NOT EXISTS pod_active_version (
                    pod_id TEXT PRIMARY KEY,
                    active_version INTEGER NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS dead_probe_quarantine (
                    pod_id TEXT NOT NULL,
                    rack_id TEXT NOT NULL,
                    channel TEXT NOT NULL,
                    baseline_version INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    stuck_value REAL,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (pod_id, rack_id, channel)
                );

                CREATE TABLE IF NOT EXISTS throttle_ledger (
                    idempotency_key TEXT PRIMARY KEY,
                    pod_id TEXT NOT NULL,
                    rack_id TEXT NOT NULL,
                    baseline_version INTEGER NOT NULL,
                    action TEXT NOT NULL,
                    power_cap_kw REAL NOT NULL,
                    anomaly_score REAL NOT NULL,
                    drift_score REAL NOT NULL,
                    status TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS rollback_audit (
                    audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    pod_id TEXT NOT NULL,
                    from_version INTEGER NOT NULL,
                    to_version INTEGER NOT NULL,
                    new_version INTEGER NOT NULL,
                    invalidated_decisions INTEGER NOT NULL,
                    operator TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS loop_cooling_baselines (
                    pod_id TEXT NOT NULL,
                    loop_id TEXT NOT NULL,
                    baseline_version INTEGER NOT NULL,
                    channel_means_json TEXT NOT NULL,
                    channel_stds_json TEXT NOT NULL,
                    operator TEXT NOT NULL,
                    source_action TEXT NOT NULL,
                    parent_version INTEGER,
                    created_at REAL NOT NULL,
                    PRIMARY KEY (pod_id, loop_id, baseline_version)
                );

                CREATE TABLE IF NOT EXISTS loop_active_version (
                    pod_id TEXT NOT NULL,
                    loop_id TEXT NOT NULL,
                    active_version INTEGER NOT NULL,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (pod_id, loop_id)
                );

                CREATE INDEX IF NOT EXISTS idx_loop_baselines_lookup
                    ON loop_cooling_baselines (pod_id, loop_id, baseline_version);
                """
            )
            self._conn.commit()

    def journal_mode(self) -> str:
        with self._lock:
            row = self._conn.execute("PRAGMA journal_mode").fetchone()
            return str(row[0]).lower() if row is not None else "unknown"

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ----------------------------------------------------- loop-scoped baselines
    def _current_loop_version_unlocked(self, pod_id: str, loop_id: str) -> int:
        row = self._conn.execute(
            "SELECT active_version FROM loop_active_version WHERE pod_id = ? AND loop_id = ?",
            (pod_id, loop_id),
        ).fetchone()
        return int(row["active_version"]) if row is not None else 0

    def publish_loop_baseline(
        self,
        pod_id: str,
        loop_id: str,
        channel_means: dict[str, float],
        channel_stds: dict[str, float],
        operator: str = "thermal-ops",
        expected_version: int | None = None,
        source_action: str = "PUBLISH",
        parent_version: int | None = None,
    ) -> CoolingBaselineRecord:
        """Atomically publish a calibration version scoped to one coolant loop.

        Version sequences are independent per ``(pod_id, loop_id)`` so two loops
        of the same pod can roll out calibrations concurrently without
        clashing.  Throttle ledgers are intentionally untouched here because they
        are governed by the pod-level baseline lifecycle.
        """
        self._validate_baseline_maps(channel_means, channel_stds)
        now = time.time()
        with self._lock:
            cur_ver = self._current_loop_version_unlocked(pod_id, loop_id)
            if cur_ver > 0:
                if expected_version is not None and expected_version != cur_ver:
                    raise StateDbError(
                        StateDbErrorCode.ERR_STALE_VERSION,
                        f"loop {pod_id}/{loop_id} active version is {cur_ver}, "
                        f"got expected_version={expected_version}",
                    )
            elif expected_version not in (None, 0):
                raise StateDbError(
                    StateDbErrorCode.ERR_STALE_VERSION,
                    f"loop {pod_id}/{loop_id} has no baseline yet (version 0), "
                    f"got expected_version={expected_version}",
                )
            new_ver = cur_ver + 1
            norm_means = {str(k): float(v) for k, v in channel_means.items()}
            norm_stds = {str(k): float(v) for k, v in channel_stds.items()}
            self._conn.execute(
                """
                INSERT INTO loop_cooling_baselines (
                    pod_id, loop_id, baseline_version, channel_means_json,
                    channel_stds_json, operator, source_action, parent_version, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pod_id,
                    loop_id,
                    new_ver,
                    json.dumps(norm_means, sort_keys=True),
                    json.dumps(norm_stds, sort_keys=True),
                    operator,
                    source_action,
                    parent_version if parent_version is not None else (cur_ver or None),
                    now,
                ),
            )
            self._conn.execute(
                """
                INSERT INTO loop_active_version (pod_id, loop_id, active_version, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(pod_id, loop_id) DO UPDATE SET
                    active_version = excluded.active_version,
                    updated_at = excluded.updated_at
                """,
                (pod_id, loop_id, new_ver, now),
            )
            self._conn.commit()
            return CoolingBaselineRecord(
                pod_id=pod_id,
                loop_id=loop_id,
                baseline_version=new_ver,
                channel_means=norm_means,
                channel_stds=norm_stds,
                operator=operator,
                created_at=now,
                source_action=source_action,
                parent_version=parent_version if parent_version is not None else (cur_ver or None),
            )

    def get_active_loop_baseline(
        self, pod_id: str, loop_id: str
    ) -> CoolingBaselineRecord | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT b.*
                FROM loop_cooling_baselines b
                JOIN loop_active_version p
                  ON b.pod_id = p.pod_id AND b.loop_id = p.loop_id
                 AND b.baseline_version = p.active_version
                WHERE p.pod_id = ? AND p.loop_id = ?
                """,
                (pod_id, loop_id),
            ).fetchone()
            return self._row_to_baseline(row) if row is not None else None

    def get_loop_baseline_version(
        self, pod_id: str, loop_id: str, version: int
    ) -> CoolingBaselineRecord | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT * FROM loop_cooling_baselines
                WHERE pod_id = ? AND loop_id = ? AND baseline_version = ?
                """,
                (pod_id, loop_id, version),
            ).fetchone()
            return self._row_to_baseline(row) if row is not None else None

    def list_loop_baselines(self, pod_id: str) -> list[CoolingBaselineRecord]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM loop_cooling_baselines
                WHERE pod_id = ?
                ORDER BY loop_id, baseline_version
                """,
                (pod_id,),
            ).fetchall()
            return [self._row_to_baseline(r) for r in rows]

    def rollback_loop_baseline(
        self,
        pod_id: str,
        loop_id: str,
        target_version: int,
        expected_version: int,
        operator: str = "thermal-ops",
        reason: str = "operator_rollback",
    ) -> tuple[CoolingBaselineRecord, RollbackAuditRecord]:
        """Roll a single loop back to a prior calibration via a new monotonic version."""
        with self._lock:
            cur_ver = self._current_loop_version_unlocked(pod_id, loop_id)
            if cur_ver == 0:
                raise StateDbError(
                    StateDbErrorCode.ERR_BASELINE_NOT_FOUND,
                    f"loop {pod_id}/{loop_id} has no baseline to roll back",
                )
            if expected_version != cur_ver:
                raise StateDbError(
                    StateDbErrorCode.ERR_STALE_VERSION,
                    f"loop {pod_id}/{loop_id} active version is {cur_ver}, "
                    f"got expected_version={expected_version}",
                )
            target = self.get_loop_baseline_version(pod_id, loop_id, target_version)
            if target is None or target_version >= cur_ver:
                raise StateDbError(
                    StateDbErrorCode.ERR_ROLLBACK_TARGET_INVALID,
                    f"invalid rollback target_version={target_version} for active v{cur_ver} "
                    f"on loop {pod_id}/{loop_id}",
                )
            new_record = self.publish_loop_baseline(
                pod_id=pod_id,
                loop_id=loop_id,
                channel_means=target.channel_means,
                channel_stds=target.channel_stds,
                operator=operator,
                expected_version=cur_ver,
                source_action="ROLLBACK",
                parent_version=target_version,
            )
            now = time.time()
            cur = self._conn.execute(
                """
                INSERT INTO rollback_audit (
                    pod_id, from_version, to_version, new_version,
                    invalidated_decisions, operator, reason, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pod_id,
                    cur_ver,
                    target_version,
                    new_record.baseline_version,
                    0,
                    operator,
                    f"{reason} (loop={loop_id})",
                    now,
                ),
            )
            audit_id = int(cur.lastrowid or 0)
            self._conn.commit()
            audit = RollbackAuditRecord(
                audit_id=audit_id,
                pod_id=pod_id,
                from_version=cur_ver,
                to_version=target_version,
                new_version=new_record.baseline_version,
                invalidated_decisions=0,
                operator=operator,
                reason=f"{reason} (loop={loop_id})",
                created_at=now,
            )
            return new_record, audit

    def _current_version_unlocked(self, pod_id: str) -> int:
        row = self._conn.execute(
            "SELECT active_version FROM pod_active_version WHERE pod_id = ?",
            (pod_id,),
        ).fetchone()
        return int(row["active_version"]) if row is not None else 0

    def _validate_baseline_maps(
        self,
        channel_means: dict[str, float],
        channel_stds: dict[str, float],
    ) -> None:
        if not channel_means:
            raise StateDbError(
                StateDbErrorCode.ERR_INVALID_PAYLOAD,
                "channel_means must not be empty",
            )
        for ch, mean in channel_means.items():
            if not math.isfinite(float(mean)):
                raise StateDbError(
                    StateDbErrorCode.ERR_INVALID_PAYLOAD,
                    f"non-finite baseline mean for {ch}",
                )
        for ch, std in channel_stds.items():
            fstd = float(std)
            if not math.isfinite(fstd) or fstd < 0.0:
                raise StateDbError(
                    StateDbErrorCode.ERR_INVALID_PAYLOAD,
                    f"invalid baseline std for {ch}: {std!r}",
                )

    def publish_baseline(
        self,
        pod_id: str,
        loop_id: str,
        channel_means: dict[str, float],
        channel_stds: dict[str, float],
        operator: str = "system",
        expected_version: int | None = None,
        source_action: str = "PUBLISH",
        parent_version: int | None = None,
    ) -> tuple[CoolingBaselineRecord, int]:
        """Atomically publish a new baseline version with optimistic lock verification."""
        self._validate_baseline_maps(channel_means, channel_stds)
        now = time.time()
        with self._lock:
            cur_ver = self._current_version_unlocked(pod_id)
            if cur_ver > 0:
                if expected_version is not None and expected_version != cur_ver:
                    raise StateDbError(
                        StateDbErrorCode.ERR_STALE_VERSION,
                        f"pod {pod_id} active version is {cur_ver}, got expected_version={expected_version}",
                    )
            elif expected_version not in (None, 0):
                raise StateDbError(
                    StateDbErrorCode.ERR_STALE_VERSION,
                    f"pod {pod_id} has no baseline yet (version 0), got expected_version={expected_version}",
                )
            new_ver = cur_ver + 1
            norm_means = {str(k): float(v) for k, v in channel_means.items()}
            norm_stds = {str(k): float(v) for k, v in channel_stds.items()}
            self._conn.execute(
                """
                INSERT INTO cooling_baselines (
                    pod_id, baseline_version, loop_id, channel_means_json,
                    channel_stds_json, operator, source_action, parent_version, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pod_id,
                    new_ver,
                    loop_id,
                    json.dumps(norm_means, sort_keys=True),
                    json.dumps(norm_stds, sort_keys=True),
                    operator,
                    source_action,
                    parent_version if parent_version is not None else (cur_ver or None),
                    now,
                ),
            )
            self._conn.execute(
                """
                INSERT INTO pod_active_version (pod_id, active_version, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(pod_id) DO UPDATE SET
                    active_version = excluded.active_version,
                    updated_at = excluded.updated_at
                """,
                (pod_id, new_ver, now),
            )
            cur = self._conn.execute(
                """
                UPDATE throttle_ledger
                SET status = 'INVALIDATED',
                    reason = reason || ' [superseded by baseline v' || ? || ']'
                WHERE pod_id = ? AND status = 'ACTIVE' AND baseline_version < ?
                """,
                (new_ver, pod_id, new_ver),
            )
            invalidated = cur.rowcount if cur.rowcount is not None else 0
            self._conn.commit()
            record = CoolingBaselineRecord(
                pod_id=pod_id,
                loop_id=loop_id,
                baseline_version=new_ver,
                channel_means=norm_means,
                channel_stds=norm_stds,
                operator=operator,
                created_at=now,
                source_action=source_action,
                parent_version=parent_version if parent_version is not None else (cur_ver or None),
            )
            return record, invalidated

    def get_active_baseline(self, pod_id: str) -> CoolingBaselineRecord | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT b.*
                FROM cooling_baselines b
                JOIN pod_active_version p
                  ON b.pod_id = p.pod_id AND b.baseline_version = p.active_version
                WHERE p.pod_id = ?
                """,
                (pod_id,),
            ).fetchone()
            return self._row_to_baseline(row) if row is not None else None

    def get_baseline_version(self, pod_id: str, version: int) -> CoolingBaselineRecord | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT * FROM cooling_baselines
                WHERE pod_id = ? AND baseline_version = ?
                """,
                (pod_id, version),
            ).fetchone()
            return self._row_to_baseline(row) if row is not None else None

    def rollback_baseline(
        self,
        pod_id: str,
        target_version: int,
        expected_version: int,
        operator: str = "thermal-ops",
        reason: str = "operator_rollback",
    ) -> tuple[CoolingBaselineRecord, RollbackAuditRecord]:
        """Roll back to a prior baseline snapshot by publishing a new monotonic version."""
        with self._lock:
            cur_ver = self._current_version_unlocked(pod_id)
            if cur_ver == 0:
                raise StateDbError(
                    StateDbErrorCode.ERR_BASELINE_NOT_FOUND,
                    f"pod {pod_id} has no baseline to roll back",
                )
            if expected_version != cur_ver:
                raise StateDbError(
                    StateDbErrorCode.ERR_STALE_VERSION,
                    f"pod {pod_id} active version is {cur_ver}, got expected_version={expected_version}",
                )
            target = self.get_baseline_version(pod_id, target_version)
            if target is None or target_version >= cur_ver:
                raise StateDbError(
                    StateDbErrorCode.ERR_ROLLBACK_TARGET_INVALID,
                    f"invalid rollback target_version={target_version} for active v{cur_ver}",
                )
            new_record, invalidated = self.publish_baseline(
                pod_id=pod_id,
                loop_id=target.loop_id,
                channel_means=target.channel_means,
                channel_stds=target.channel_stds,
                operator=operator,
                expected_version=cur_ver,
                source_action="ROLLBACK",
                parent_version=target_version,
            )
            now = time.time()
            cur = self._conn.execute(
                """
                INSERT INTO rollback_audit (
                    pod_id, from_version, to_version, new_version,
                    invalidated_decisions, operator, reason, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pod_id,
                    cur_ver,
                    target_version,
                    new_record.baseline_version,
                    invalidated,
                    operator,
                    reason,
                    now,
                ),
            )
            audit_id = int(cur.lastrowid or 0)
            self._conn.commit()
            audit = RollbackAuditRecord(
                audit_id=audit_id,
                pod_id=pod_id,
                from_version=cur_ver,
                to_version=target_version,
                new_version=new_record.baseline_version,
                invalidated_decisions=invalidated,
                operator=operator,
                reason=reason,
                created_at=now,
            )
            return new_record, audit

    def upsert_quarantine(
        self,
        pod_id: str,
        rack_id: str,
        channel: str,
        baseline_version: int,
        reason: str,
        stuck_value: float | None = None,
        status: str = "ACTIVE",
    ) -> QuarantineRecord:
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO dead_probe_quarantine (
                    pod_id, rack_id, channel, baseline_version,
                    status, reason, stuck_value, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(pod_id, rack_id, channel) DO UPDATE SET
                    baseline_version = excluded.baseline_version,
                    status = excluded.status,
                    reason = excluded.reason,
                    stuck_value = excluded.stuck_value,
                    updated_at = excluded.updated_at
                """,
                (pod_id, rack_id, channel, baseline_version, status, reason, stuck_value, now),
            )
            self._conn.commit()
            return QuarantineRecord(
                pod_id=pod_id,
                rack_id=rack_id,
                channel=channel,
                baseline_version=baseline_version,
                status=status,
                reason=reason,
                stuck_value=stuck_value,
                updated_at=now,
            )

    def replace_probe_and_bump_version(
        self,
        pod_id: str,
        rack_id: str,
        channel: str,
        operator: str = "field-tech",
        expected_version: int | None = None,
    ) -> tuple[CoolingBaselineRecord, int]:
        """Clear a replaced sensor from quarantine and bump baseline version atomically."""
        with self._lock:
            active = self.get_active_baseline(pod_id)
            if active is None:
                raise StateDbError(
                    StateDbErrorCode.ERR_BASELINE_NOT_FOUND,
                    f"no active baseline for pod {pod_id}",
                )
            exp = active.baseline_version if expected_version is None else expected_version
            new_base, invalidated = self.publish_baseline(
                pod_id=pod_id,
                loop_id=active.loop_id,
                channel_means=active.channel_means,
                channel_stds=active.channel_stds,
                operator=operator,
                expected_version=exp,
                source_action="SENSOR_REPLACEMENT",
                parent_version=active.baseline_version,
            )
            self.upsert_quarantine(
                pod_id=pod_id,
                rack_id=rack_id,
                channel=channel,
                baseline_version=new_base.baseline_version,
                reason="probe_replaced",
                stuck_value=None,
                status="CLEARED",
            )
            return new_base, invalidated

    def list_quarantines(self, pod_id: str, active_only: bool = True) -> list[QuarantineRecord]:
        with self._lock:
            if active_only:
                rows = self._conn.execute(
                    """
                    SELECT * FROM dead_probe_quarantine
                    WHERE pod_id = ? AND status = 'ACTIVE'
                    ORDER BY rack_id, channel
                    """,
                    (pod_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT * FROM dead_probe_quarantine
                    WHERE pod_id = ?
                    ORDER BY updated_at DESC, rack_id, channel
                    """,
                    (pod_id,),
                ).fetchall()
            return [
                QuarantineRecord(
                    pod_id=str(r["pod_id"]),
                    rack_id=str(r["rack_id"]),
                    channel=str(r["channel"]),
                    baseline_version=int(r["baseline_version"]),
                    status=str(r["status"]),
                    reason=str(r["reason"]),
                    stuck_value=float(r["stuck_value"]) if r["stuck_value"] is not None else None,
                    updated_at=float(r["updated_at"]),
                )
                for r in rows
            ]

    def record_throttle_decision(
        self,
        record: ThrottleLedgerRecord,
    ) -> tuple[ThrottleLedgerRecord, bool]:
        """Idempotently store a throttling decision if its baseline version is current."""
        with self._lock:
            existing = self._conn.execute(
                "SELECT * FROM throttle_ledger WHERE idempotency_key = ?",
                (record.idempotency_key,),
            ).fetchone()
            if existing is not None:
                return self._row_to_ledger(existing), False
            cur_ver = self._current_version_unlocked(record.pod_id)
            if cur_ver > 0 and record.baseline_version != cur_ver:
                raise StateDbError(
                    StateDbErrorCode.ERR_STALE_VERSION,
                    f"refusing stale throttle decision for pod {record.pod_id}: "
                    f"decision v{record.baseline_version} != active v{cur_ver}",
                )
            self._conn.execute(
                """
                INSERT INTO throttle_ledger (
                    idempotency_key, pod_id, rack_id, baseline_version, action,
                    power_cap_kw, anomaly_score, drift_score, status, reason, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.idempotency_key,
                    record.pod_id,
                    record.rack_id,
                    record.baseline_version,
                    record.action,
                    record.power_cap_kw,
                    record.anomaly_score,
                    record.drift_score,
                    record.status,
                    record.reason,
                    record.created_at,
                ),
            )
            self._conn.commit()
            return record, True

    def list_throttle_ledger(
        self,
        pod_id: str,
        active_only: bool = False,
    ) -> list[ThrottleLedgerRecord]:
        with self._lock:
            if active_only:
                rows = self._conn.execute(
                    """
                    SELECT * FROM throttle_ledger
                    WHERE pod_id = ? AND status = 'ACTIVE'
                    ORDER BY created_at DESC
                    """,
                    (pod_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT * FROM throttle_ledger
                    WHERE pod_id = ?
                    ORDER BY created_at DESC
                    """,
                    (pod_id,),
                ).fetchall()
            return [self._row_to_ledger(r) for r in rows]

    def list_rollback_audits(self, pod_id: str) -> list[RollbackAuditRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM rollback_audit WHERE pod_id = ? ORDER BY audit_id DESC",
                (pod_id,),
            ).fetchall()
            return [
                RollbackAuditRecord(
                    audit_id=int(r["audit_id"]),
                    pod_id=str(r["pod_id"]),
                    from_version=int(r["from_version"]),
                    to_version=int(r["to_version"]),
                    new_version=int(r["new_version"]),
                    invalidated_decisions=int(r["invalidated_decisions"]),
                    operator=str(r["operator"]),
                    reason=str(r["reason"]),
                    created_at=float(r["created_at"]),
                )
                for r in rows
            ]

    @staticmethod
    def _row_to_baseline(row: sqlite3.Row) -> CoolingBaselineRecord:
        return CoolingBaselineRecord(
            pod_id=str(row["pod_id"]),
            loop_id=str(row["loop_id"]),
            baseline_version=int(row["baseline_version"]),
            channel_means=json.loads(str(row["channel_means_json"])),
            channel_stds=json.loads(str(row["channel_stds_json"])),
            operator=str(row["operator"]),
            created_at=float(row["created_at"]),
            source_action=str(row["source_action"]),
            parent_version=int(row["parent_version"]) if row["parent_version"] is not None else None,
        )

    @staticmethod
    def _row_to_ledger(row: sqlite3.Row) -> ThrottleLedgerRecord:
        return ThrottleLedgerRecord(
            idempotency_key=str(row["idempotency_key"]),
            pod_id=str(row["pod_id"]),
            rack_id=str(row["rack_id"]),
            baseline_version=int(row["baseline_version"]),
            action=str(row["action"]),
            power_cap_kw=float(row["power_cap_kw"]),
            anomaly_score=float(row["anomaly_score"]),
            drift_score=float(row["drift_score"]),
            status=str(row["status"]),
            reason=str(row["reason"]),
            created_at=float(row["created_at"]),
        )


class BenchmarkHarness:
    """Measure per-item latency percentiles and tracemalloc memory footprint."""

    @staticmethod
    def _percentile(sorted_vals: list[float], pct: float) -> float:
        if not sorted_vals:
            return 0.0
        idx = min(len(sorted_vals) - 1, max(0, int(math.ceil(pct * len(sorted_vals))) - 1))
        return sorted_vals[idx]

    def run(
        self,
        items: Iterable[Any],
        fn: Callable[[Any], Any],
    ) -> BenchmarkMetrics:
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        tracemalloc.reset_peak()
        latencies_ms: list[float] = []
        t_start = time.perf_counter()
        count = 0
        for item in items:
            t0 = time.perf_counter()
            fn(item)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            count += 1
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        current_mem, peak_mem = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()
        latencies_ms.sort()
        throughput = (count / (elapsed_ms / 1000.0)) if elapsed_ms > 0.0 else 0.0
        return BenchmarkMetrics(
            items_processed=count,
            elapsed_ms=elapsed_ms,
            throughput_per_sec=throughput,
            p50_latency_ms=self._percentile(latencies_ms, 0.50),
            p95_latency_ms=self._percentile(latencies_ms, 0.95),
            p99_latency_ms=self._percentile(latencies_ms, 0.99),
            peak_memory_bytes=peak_mem,
            current_memory_bytes=current_mem,
        )


class FuzzWorkloadGenerator:
    """Deterministic generator of adversarial liquid-cooling telemetry suites."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed

    def generate_suite(self) -> list[FuzzScenarioSpec]:
        rng = random.Random(self.seed)
        return [
            self._dead_sensor_with_runaway(rng),
            self._huge_energy_offset(rng),
            self._affine_unit_mix(rng),
            self._permuted_duplicates(rng),
            self._extreme_and_night_window(rng),
        ]

    def _dead_sensor_with_runaway(self, rng: random.Random) -> FuzzScenarioSpec:
        frames: list[dict[str, Any]] = []
        base_ts = 1733610000.0
        for i in range(18):
            runaway = i >= 12
            inlet = 26.0
            outlet = (49.5 + rng.uniform(0.2, 2.0)) if runaway else (34.5 + rng.uniform(-0.3, 0.3))
            it_kw = 38.0 + rng.uniform(-0.5, 0.5)
            fac_kw = it_kw * (1.42 if runaway else 1.14)
            frames.append(
                {
                    "event_id": f"fuzz-dead-{i:03d}",
                    "pod_id": "pod-fuzz-dead",
                    "rack_id": "rack-dead-01",
                    "loop_id": "loop-a",
                    "ts": base_ts + i * 5.0,
                    "inlet_temp": inlet,
                    "outlet_temp": outlet,
                    "temp_unit": "C",
                    "coolant_flow": 60.0,  # stuck flatline flow probe
                    "flow_unit": "L/min",
                    "it_power": it_kw,
                    "facility_power": fac_kw,
                    "power_unit": "kW",
                    "cumulative_energy_kwh": 1e12 + i * 0.45,
                    "probe_flags": {},
                }
            )
        return FuzzScenarioSpec(
            scenario_name="dead_sensor_with_runaway",
            seed=self.seed,
            frames=frames,
            expected_invariants=["no_zero_div", "dead_probe_quarantined", "runaway_detected"],
        )

    def _huge_energy_offset(self, rng: random.Random) -> FuzzScenarioSpec:
        frames: list[dict[str, Any]] = []
        base_ts = 1733620000.0
        for i in range(24):
            delta = rng.uniform(0.1, 2.5)
            frames.append(
                {
                    "event_id": f"fuzz-offset-{i:03d}",
                    "pod_id": "pod-fuzz-offset",
                    "rack_id": "rack-off-01",
                    "loop_id": "loop-b",
                    "ts": base_ts + i * 5.0,
                    "inlet_temp": 25.5 + rng.uniform(-0.2, 0.2),
                    "outlet_temp": 34.0 + rng.uniform(-0.3, 0.3),
                    "temp_unit": "C",
                    "coolant_flow": 62.0 + rng.uniform(-1.0, 1.0),
                    "flow_unit": "L/min",
                    "it_power": 35.0 + delta,
                    "facility_power": (35.0 + delta) * 1.14,
                    "power_unit": "kW",
                    "cumulative_energy_kwh": 1_000_000_000_000.0 + delta * 10.0,
                    "probe_flags": {},
                }
            )
        return FuzzScenarioSpec(
            scenario_name="huge_energy_offset",
            seed=self.seed,
            frames=frames,
            expected_invariants=["positive_finite_variance", "no_cancellation"],
        )

    def _affine_unit_mix(self, rng: random.Random) -> FuzzScenarioSpec:
        frames: list[dict[str, Any]] = []
        base_ts = 1733630000.0
        for i in range(16):
            inlet_c = 26.0 + rng.uniform(-0.4, 0.4)
            outlet_c = inlet_c + 8.5 + rng.uniform(-0.3, 0.3)
            flow_lpm = 62.0 + rng.uniform(-1.2, 1.2)
            it_kw = 36.0 + rng.uniform(-1.0, 1.0)
            fac_kw = it_kw * 1.14
            alt = i % 2 == 1
            frames.append(
                {
                    "event_id": f"fuzz-unit-{i:03d}",
                    "pod_id": "pod-fuzz-unit",
                    "rack_id": "rack-unit-01",
                    "loop_id": "loop-c",
                    "ts": base_ts + i * 5.0,
                    "inlet_temp": inlet_c + 273.15 if alt else inlet_c,
                    "outlet_temp": outlet_c + 273.15 if alt else outlet_c,
                    "temp_unit": "K" if alt else "C",
                    "coolant_flow": flow_lpm * 0.06 if alt else flow_lpm,
                    "flow_unit": "m3/h" if alt else "L/min",
                    "it_power": it_kw * 1000.0 if alt else it_kw,
                    "facility_power": fac_kw * 1000.0 if alt else fac_kw,
                    "power_unit": "W" if alt else "kW",
                    "cumulative_energy_kwh": 5e9 + i * 1.2,
                    "probe_flags": {},
                }
            )
        return FuzzScenarioSpec(
            scenario_name="affine_unit_mix",
            seed=self.seed,
            frames=frames,
            expected_invariants=["affine_unit_invariance"],
        )

    def _permuted_duplicates(self, rng: random.Random) -> FuzzScenarioSpec:
        frames: list[dict[str, Any]] = []
        base_ts = 1733640000.0
        for i in range(20):
            frames.append(
                {
                    "event_id": f"fuzz-perm-{i:03d}",
                    "pod_id": "pod-fuzz-perm",
                    "rack_id": "rack-perm-01",
                    "loop_id": "loop-d",
                    "ts": base_ts + i * 2.0,
                    "inlet_temp": 26.0 + (i % 5) * 0.15,
                    "outlet_temp": 34.5 + (i % 4) * 0.25,
                    "temp_unit": "C",
                    "coolant_flow": 61.5 + (i % 3) * 0.6,
                    "flow_unit": "L/min",
                    "it_power": 35.5 + (i % 6) * 0.4,
                    "facility_power": (35.5 + (i % 6) * 0.4) * 1.14,
                    "power_unit": "kW",
                    "cumulative_energy_kwh": 2e8 + i * 0.9,
                    "probe_flags": {},
                }
            )
        rng.shuffle(frames)
        # Inject duplicate event deliveries
        frames.extend(frames[:4])
        return FuzzScenarioSpec(
            scenario_name="permuted_duplicates",
            seed=self.seed,
            frames=frames,
            expected_invariants=["order_invariance", "deduplicated"],
        )

    def _extreme_and_night_window(self, rng: random.Random) -> FuzzScenarioSpec:
        frames: list[dict[str, Any]] = []
        base_ts = 1733650000.0
        for i in range(12):
            frames.append(
                {
                    "event_id": f"fuzz-night-{i:03d}",
                    "pod_id": "pod-fuzz-extreme",
                    "rack_id": "rack-ext-01",
                    "loop_id": "loop-e",
                    "ts": base_ts + i * 5.0,
                    "inlet_temp": 24.0,
                    "outlet_temp": 32.0,
                    "temp_unit": "C",
                    "coolant_flow": 58.0,
                    "flow_unit": "L/min",
                    "it_power": 0.0 if i == 5 else 20.0,
                    "facility_power": 2.5 if i == 5 else 22.8,
                    "power_unit": "kW",
                    "cumulative_energy_kwh": 9e11 + i * 0.2,
                    "probe_flags": {},
                }
            )
        frames.append(
            {
                "event_id": "fuzz-extreme-spike",
                "pod_id": "pod-fuzz-extreme",
                "rack_id": "rack-ext-01",
                "loop_id": "loop-e",
                "ts": base_ts + 70.0,
                "inlet_temp": 25.0,
                "outlet_temp": 1_000_025.0,
                "temp_unit": "C",
                "coolant_flow": 0.001,
                "flow_unit": "L/min",
                "it_power": 45.0,
                "facility_power": 9_000_000.0,
                "power_unit": "kW",
                "cumulative_energy_kwh": 9e11 + 50.0,
                "probe_flags": {},
            }
        )
        return FuzzScenarioSpec(
            scenario_name="extreme_and_night_window",
            seed=self.seed,
            frames=frames,
            expected_invariants=["bounded_probability", "zero_load_preserved", "finite_drift"],
        )
