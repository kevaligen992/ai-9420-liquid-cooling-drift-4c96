"""Version-pinned rack power-cap and CDU throttling arbiter with hysteresis."""

from __future__ import annotations

import hashlib
import time

from liquid_cooling_pue.anomaly_scorer.contracts import (
    AnomalyAssessment,
    AnomalyCategory,
)
from liquid_cooling_pue.cooling_drift.contracts import (
    CoolingDriftReport,
    DriftSeverity,
)
from liquid_cooling_pue.dc_state_db.contracts import ThrottleLedgerRecord
from liquid_cooling_pue.dead_probe_guard.contracts import DeadProbeAssessment

from .contracts import (
    CapAction,
    CapControllerConfig,
    CapDecision,
    ControllerError,
    ControllerErrorCode,
)


class RackCapArbiter:
    """Arbitrate thermal protection vs compute throughput tied to active baseline versions."""

    def __init__(self, config: CapControllerConfig | None = None) -> None:
        self.config = config or CapControllerConfig()
        self.config.validate()
        self._active_versions: dict[str, int] = {}
        self._rack_actions: dict[tuple[str, str], CapAction] = {}
        self._rack_caps_kw: dict[tuple[str, str], float] = {}
        self._latest_decisions: dict[tuple[str, str], CapDecision] = {}

    def sync_baseline_version(self, pod_id: str, baseline_version: int) -> int:
        """Advance active baseline version and clear stale rack hysteresis states."""
        prev = self._active_versions.get(pod_id, 0)
        self._active_versions[pod_id] = baseline_version
        cleared = 0
        if prev != baseline_version and prev > 0:
            for key in [k for k in self._rack_actions if k[0] == pod_id]:
                self._rack_actions[key] = CapAction.NOMINAL
                self._rack_caps_kw[key] = self.config.default_rack_cap_kw
                cleared += 1
        return cleared

    def active_version(self, pod_id: str) -> int:
        return self._active_versions.get(pod_id, 0)

    def current_action(self, pod_id: str, rack_id: str) -> CapAction:
        return self._rack_actions.get((pod_id, rack_id), CapAction.NOMINAL)

    def latest_pod_decisions(self, pod_id: str) -> list[CapDecision]:
        return [
            dec
            for (p_id, _), dec in sorted(self._latest_decisions.items())
            if p_id == pod_id
        ]

    @staticmethod
    def build_idempotency_key(
        pod_id: str,
        rack_id: str,
        baseline_version: int,
        event_id: str,
    ) -> str:
        raw = f"{pod_id}:{rack_id}:v{baseline_version}:{event_id}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:32]

    def evaluate(
        self,
        anomaly: AnomalyAssessment,
        drift: CoolingDriftReport,
        dead_assessment: DeadProbeAssessment,
    ) -> CapDecision:
        """Evaluate power-cap action while enforcing active baseline version alignment."""
        pod_id = anomaly.pod_id
        rack_id = anomaly.rack_id
        expected_ver = self._active_versions.get(pod_id, 0)
        if expected_ver > 0 and anomaly.baseline_version != expected_ver:
            raise ControllerError(
                ControllerErrorCode.ERR_STALE_BASELINE_VERSION,
                f"stale anomaly baseline v{anomaly.baseline_version} for pod {pod_id} "
                f"(active v{expected_ver})",
            )
        if expected_ver > 0 and drift.baseline_version not in (0, expected_ver):
            raise ControllerError(
                ControllerErrorCode.ERR_STALE_BASELINE_VERSION,
                f"stale drift baseline v{drift.baseline_version} for pod {pod_id} "
                f"(active v{expected_ver})",
            )

        version = expected_ver if expected_ver > 0 else anomaly.baseline_version
        prev_action = self._rack_actions.get((pod_id, rack_id), CapAction.NOMINAL)
        score = anomaly.anomaly_probability
        drift_val = drift.overall_drift
        outlet_temp = anomaly.outlet_temp_c

        action, reason = self._select_action(
            prev_action=prev_action,
            score=score,
            category=anomaly.category,
            runaway=anomaly.thermal_runaway_detected,
            ambient_shift=anomaly.ambient_shift_detected,
            outlet_temp=outlet_temp,
            drift_severity=drift.severity,
            quorum_met=dead_assessment.quorum_met,
            dead_count=len(dead_assessment.dead_channels),
        )

        target_cap = self._compute_power_cap_kw(action)
        self._rack_actions[(pod_id, rack_id)] = action
        self._rack_caps_kw[(pod_id, rack_id)] = target_cap

        idem_key = self.build_idempotency_key(pod_id, rack_id, version, anomaly.event_id)
        decision = CapDecision(
            idempotency_key=idem_key,
            pod_id=pod_id,
            rack_id=rack_id,
            baseline_version=version,
            action=action,
            target_power_cap_kw=target_cap,
            previous_action=prev_action,
            anomaly_score=score,
            drift_score=drift_val,
            cdu_isolation_requested=(action is CapAction.ISOLATE_CDU),
            quorum_met=dead_assessment.quorum_met,
            reason=reason,
            evaluated_at=time.time(),
        )
        self._latest_decisions[(pod_id, rack_id)] = decision
        return decision

    def _select_action(
        self,
        prev_action: CapAction,
        score: float,
        category: AnomalyCategory,
        runaway: bool,
        ambient_shift: bool,
        outlet_temp: float | None,
        drift_severity: DriftSeverity,
        quorum_met: bool,
        dead_count: int,
    ) -> tuple[CapAction, str]:
        cfg = self.config

        # Immediate hard safety override for CDU thermal runaway or outlet limit breach.
        if outlet_temp is not None and outlet_temp >= cfg.max_cdu_outlet_temp_c:
            return (
                CapAction.ISOLATE_CDU,
                f"outlet coolant {outlet_temp:.1f}C breached limit {cfg.max_cdu_outlet_temp_c:.1f}C",
            )
        if runaway and score >= cfg.isolate_score_threshold:
            return (
                CapAction.ISOLATE_CDU,
                f"thermal runaway confirmed with score={score:.3f}",
            )

        # Benign ambient inlet temperature shift: avoid unnecessary compute throttling.
        if ambient_shift and not runaway:
            if drift_severity is DriftSeverity.CRITICAL:
                return CapAction.ADVISORY, "ambient shift accompanied by efficiency drift"
            return CapAction.NOMINAL, "ambient inlet shift without thermal efficiency loss"

        # If probe quorum is lost without runaway evidence, issue ADVISORY rather than blind throttling.
        if not quorum_met and not runaway:
            return (
                CapAction.ADVISORY,
                f"probe quorum degraded ({dead_count} quarantined); operator inspection required",
            )

        # Standard escalation path.
        if score >= cfg.isolate_score_threshold and category is AnomalyCategory.THERMAL_RUNAWAY:
            return CapAction.ISOLATE_CDU, f"critical runaway anomaly score={score:.3f}"

        if score >= cfg.throttle_score_threshold or (
            drift_severity is DriftSeverity.CRITICAL and score >= cfg.advisory_score_threshold
        ):
            return (
                CapAction.THROTTLE_RACK,
                f"pue/thermal anomaly score={score:.3f} drift={drift_severity.value}",
            )

        # Hysteresis hold when stepping down from ISOLATE_CDU or THROTTLE_RACK.
        if prev_action is CapAction.ISOLATE_CDU:
            if score >= cfg.isolate_score_threshold - cfg.hysteresis_margin:
                return CapAction.ISOLATE_CDU, "hysteresis hold in ISOLATE_CDU"
            if score >= cfg.throttle_score_threshold - cfg.hysteresis_margin:
                return CapAction.THROTTLE_RACK, "stepped down from ISOLATE_CDU to THROTTLE_RACK"

        if prev_action is CapAction.THROTTLE_RACK:
            if score >= cfg.throttle_score_threshold - cfg.hysteresis_margin:
                return CapAction.THROTTLE_RACK, "hysteresis hold in THROTTLE_RACK"

        if score >= cfg.advisory_score_threshold or drift_severity in (
            DriftSeverity.ADVISORY,
            DriftSeverity.CRITICAL,
        ):
            return (
                CapAction.ADVISORY,
                f"elevated monitoring signal score={score:.3f} drift={drift_severity.value}",
            )

        return CapAction.NOMINAL, "within nominal liquid cooling envelope"

    def _compute_power_cap_kw(self, action: CapAction) -> float:
        base = self.config.default_rack_cap_kw
        if action is CapAction.ISOLATE_CDU:
            return round(base * (1.0 - self.config.isolate_reduction_ratio), 3)
        if action is CapAction.THROTTLE_RACK:
            return round(base * (1.0 - self.config.throttle_reduction_ratio), 3)
        return round(base, 3)

    @staticmethod
    def to_ledger_record(decision: CapDecision) -> ThrottleLedgerRecord:
        return ThrottleLedgerRecord(
            idempotency_key=decision.idempotency_key,
            pod_id=decision.pod_id,
            rack_id=decision.rack_id,
            baseline_version=decision.baseline_version,
            action=decision.action.value,
            power_cap_kw=decision.target_power_cap_kw,
            anomaly_score=decision.anomaly_score,
            drift_score=decision.drift_score,
            status="ACTIVE",
            reason=decision.reason,
            created_at=decision.evaluated_at,
        )
