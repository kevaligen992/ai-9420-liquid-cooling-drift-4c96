"""Runtime orchestrator wiring all eight liquid-cooling PUE domain modules."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import tempfile
import threading
from typing import Any

from .anomaly_scorer import (
    AnomalyAssessment,
    AnomalyScorerConfig,
    StableAnomalyScorer,
)
from .calibration_guard import (
    CalibrationGuard,
    CalibrationGuardConfig,
    CalibrationWarningReport,
)
from .cap_controller import (
    CapAction,
    CapControllerConfig,
    CapDecision,
    RackCapArbiter,
)
from .cooling_drift import (
    CoolingDriftMonitor,
    CoolingDriftReport,
    DriftConfig,
)
from .dc_state_db import (
    BenchmarkHarness,
    CoolingBaselineRecord,
    CoolingStateStore,
    FuzzWorkloadGenerator,
    RollbackAuditRecord,
)
from .dead_probe_guard import (
    DeadProbeAssessment,
    DeadProbeConfig,
    DeadProbeGuard,
)
from .delta_moments import MultivariateMomentEngine
from .rack_telemetry import (
    BoundedTelemetryIngestor,
    ChannelQuality,
    IngestConfig,
)
from .sensor_norm import PodLoopNormalizer

DEFAULT_BASELINE_MEANS: dict[str, float] = {
    "delta_t_c": 8.5,
    "coolant_flow_lpm": 62.0,
    "pue": 1.14,
    "it_power_kw": 36.0,
    "facility_power_kw": 41.04,
    "inlet_temp_c": 26.0,
    "outlet_temp_c": 34.5,
}
DEFAULT_BASELINE_STDS: dict[str, float] = {
    "delta_t_c": 0.9,
    "coolant_flow_lpm": 3.5,
    "pue": 0.025,
    "it_power_kw": 4.0,
    "facility_power_kw": 4.6,
    "inlet_temp_c": 1.2,
    "outlet_temp_c": 1.5,
}


@dataclass(frozen=True)
class RuntimeConfig:
    """Top-level configuration container for the liquid cooling runtime."""

    data_dir: Path
    telemetry: IngestConfig
    dead_probe: DeadProbeConfig
    anomaly: AnomalyScorerConfig
    drift: DriftConfig
    controller: CapControllerConfig
    calibration: CalibrationGuardConfig

    @classmethod
    def load(
        cls,
        data_dir: str | Path | None = None,
        config_path: str | Path | None = None,
    ) -> RuntimeConfig:
        resolved_dir = cls._resolve_data_dir(data_dir)
        raw: dict[str, Any] = {}
        cfg_file = config_path or os.environ.get("APP_CONFIG_PATH")
        if cfg_file and Path(cfg_file).is_file():
            raw = json.loads(Path(cfg_file).read_text(encoding="utf-8"))
        else:
            default_cfg = Path(__file__).resolve().parents[2] / "configs" / "profile.json"
            if default_cfg.is_file():
                raw = json.loads(default_cfg.read_text(encoding="utf-8"))

        tel = raw.get("telemetry", {})
        dp = raw.get("dead_probe", {})
        an = raw.get("anomaly", {})
        dr = raw.get("drift", {})
        ct = raw.get("controller", {})
        cg = raw.get("calibration", {})

        return cls(
            data_dir=resolved_dir,
            telemetry=IngestConfig(
                reorder_window_size=int(tel.get("reorder_window_size", 64)),
                max_lateness_sec=float(tel.get("max_lateness_sec", 300.0)),
                dedup_cache_size=int(tel.get("dedup_cache_size", 2048)),
            ),
            dead_probe=DeadProbeConfig(
                min_window_samples=int(dp.get("min_window_samples", 6)),
                flatline_variance_epsilon=float(dp.get("flatline_variance_epsilon", 1e-12)),
                max_consecutive_identical=int(dp.get("max_consecutive_identical", 6)),
                min_healthy_channel_ratio=float(dp.get("min_healthy_channel_ratio", 0.5)),
            ),
            anomaly=AnomalyScorerConfig(
                advisory_score_threshold=float(an.get("advisory_score_threshold", 0.55)),
                throttle_score_threshold=float(an.get("throttle_score_threshold", 0.78)),
                isolate_score_threshold=float(an.get("isolate_score_threshold", 0.92)),
                ambient_delta_t_tolerance_c=float(an.get("ambient_delta_t_tolerance_c", 1.8)),
                score_logit_clip=float(an.get("score_logit_clip", 40.0)),
            ),
            drift=DriftConfig(
                window_size=int(dr.get("window_size", 48)),
                histogram_bins=int(dr.get("histogram_bins", 12)),
                smoothing_alpha=float(dr.get("smoothing_alpha", 0.5)),
                advisory_drift_threshold=float(dr.get("advisory_drift_threshold", 0.18)),
                critical_drift_threshold=float(dr.get("critical_drift_threshold", 0.35)),
            ),
            controller=CapControllerConfig(
                default_rack_cap_kw=float(ct.get("default_rack_cap_kw", 42.0)),
                throttle_reduction_ratio=float(ct.get("throttle_reduction_ratio", 0.22)),
                isolate_reduction_ratio=float(ct.get("isolate_reduction_ratio", 0.65)),
                hysteresis_margin=float(ct.get("hysteresis_margin", 0.06)),
                max_cdu_outlet_temp_c=float(ct.get("max_cdu_outlet_temp_c", 52.0)),
                advisory_score_threshold=float(an.get("advisory_score_threshold", 0.55)),
                throttle_score_threshold=float(an.get("throttle_score_threshold", 0.78)),
                isolate_score_threshold=float(an.get("isolate_score_threshold", 0.92)),
            ),
            calibration=CalibrationGuardConfig(
                deviation_z_threshold=float(cg.get("deviation_z_threshold", 2.5)),
                raise_confirmations=int(cg.get("raise_confirmations", 3)),
                clear_confirmations=int(cg.get("clear_confirmations", 3)),
                sample_buffer_size=int(cg.get("sample_buffer_size", 24)),
            ),
        )

    @staticmethod
    def _resolve_data_dir(data_dir: str | Path | None) -> Path:
        if data_dir is not None:
            path = Path(data_dir)
        elif os.environ.get("APP_DATA_DIR"):
            path = Path(os.environ["APP_DATA_DIR"])
        else:
            path = Path(tempfile.gettempdir()) / "liquid_cooling_pue_data"
        path.mkdir(parents=True, exist_ok=True)
        return path


class LiquidCoolingRuntime:
    """Coordinator propagating active cooling baseline versions across all modules."""

    def __init__(self, config: RuntimeConfig | None = None) -> None:
        self.config = config or RuntimeConfig.load()
        self._lock = threading.RLock()
        self.store = CoolingStateStore(self.config.data_dir / "dc_state.db")
        self.ingestor = BoundedTelemetryIngestor(config=self.config.telemetry)
        self.normalizer = PodLoopNormalizer()
        self.dead_probe_guard = DeadProbeGuard(config=self.config.dead_probe)
        self.anomaly_scorer = StableAnomalyScorer(config=self.config.anomaly)
        self.drift_monitor = CoolingDriftMonitor(config=self.config.drift)
        self.cap_arbiter = RackCapArbiter(config=self.config.controller)
        self.calibration_guard = CalibrationGuard(config=self.config.calibration)
        self._moment_engines: dict[str, MultivariateMomentEngine] = {}
        self._latest_anomaly: dict[str, AnomalyAssessment] = {}
        self._latest_dead: dict[str, DeadProbeAssessment] = {}
        self._latest_drift: dict[str, CoolingDriftReport] = {}
        self._latest_decision: dict[str, CapDecision] = {}
        self._latest_calibration: dict[tuple[str, str], CalibrationWarningReport] = {}

    def close(self) -> None:
        self.store.close()

    def _moments(self, pod_id: str) -> MultivariateMomentEngine:
        eng = self._moment_engines.get(pod_id)
        if eng is None:
            eng = MultivariateMomentEngine(pod_id=pod_id)
            self._moment_engines[pod_id] = eng
        return eng

    def _ensure_pod_baseline(self, pod_id: str, loop_id: str = "default-loop") -> CoolingBaselineRecord:
        active = self.store.get_active_baseline(pod_id)
        if active is None:
            active, _ = self.store.publish_baseline(
                pod_id=pod_id,
                loop_id=loop_id,
                channel_means=DEFAULT_BASELINE_MEANS,
                channel_stds=DEFAULT_BASELINE_STDS,
                operator="auto-bootstrap",
            )
        self._sync_pod_modules(pod_id, active)
        return active

    def _ensure_loop_calibration(self, pod_id: str, loop_id: str) -> CoolingBaselineRecord:
        """Provision and sync the loop-scoped calibration used by the warning guard."""
        active = self.store.get_active_loop_baseline(pod_id, loop_id)
        if active is None:
            active = self.store.publish_loop_baseline(
                pod_id=pod_id,
                loop_id=loop_id,
                channel_means=DEFAULT_BASELINE_MEANS,
                channel_stds=DEFAULT_BASELINE_STDS,
                operator="auto-bootstrap",
            )
        if self.calibration_guard.active_version(pod_id, loop_id) != active.baseline_version:
            self.calibration_guard.sync_baseline(active)
        return active

    def _sync_pod_modules(self, pod_id: str, baseline: CoolingBaselineRecord) -> None:
        quarantines = self.store.list_quarantines(pod_id, active_only=False)
        self.dead_probe_guard.sync_pod_state(baseline, quarantines)
        self.normalizer.sync_baseline(baseline)
        self.drift_monitor.sync_baseline(baseline)
        self.cap_arbiter.sync_baseline_version(pod_id, baseline.baseline_version)

    def publish_baseline(
        self,
        pod_id: str,
        loop_id: str,
        channel_means: dict[str, float],
        channel_stds: dict[str, float],
        operator: str = "thermal-ops",
        expected_version: int | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            record, invalidated = self.store.publish_baseline(
                pod_id=pod_id,
                loop_id=loop_id,
                channel_means=channel_means,
                channel_stds=channel_stds,
                operator=operator,
                expected_version=expected_version,
            )
            self._sync_pod_modules(pod_id, record)
            return {
                "baseline": record.to_dict(),
                "invalidated_decisions": invalidated,
            }

    def rollback_baseline(
        self,
        pod_id: str,
        target_version: int,
        expected_version: int,
        operator: str = "thermal-ops",
        reason: str = "operator_rollback",
    ) -> dict[str, Any]:
        with self._lock:
            record, audit = self.store.rollback_baseline(
                pod_id=pod_id,
                target_version=target_version,
                expected_version=expected_version,
                operator=operator,
                reason=reason,
            )
            self._sync_pod_modules(pod_id, record)
            return {
                "baseline": record.to_dict(),
                "rollback_audit": audit.to_dict(),
            }

    def publish_loop_calibration(
        self,
        pod_id: str,
        loop_id: str,
        channel_means: dict[str, float],
        channel_stds: dict[str, float],
        operator: str = "thermal-ops",
        expected_version: int | None = None,
    ) -> dict[str, Any]:
        """Publish a new calibration version for one loop and re-score retained readings."""
        with self._lock:
            record = self.store.publish_loop_baseline(
                pod_id=pod_id,
                loop_id=loop_id,
                channel_means=channel_means,
                channel_stds=channel_stds,
                operator=operator,
                expected_version=expected_version,
            )
            report = self.calibration_guard.sync_baseline(record)
            self._latest_calibration[(pod_id, loop_id)] = report
            return {
                "baseline": record.to_dict(),
                "calibration_warning": report.to_dict(),
            }

    def rollback_loop_calibration(
        self,
        pod_id: str,
        loop_id: str,
        target_version: int,
        expected_version: int,
        operator: str = "thermal-ops",
        reason: str = "operator_rollback",
    ) -> dict[str, Any]:
        """Restore a prior loop calibration; buffered readings are re-evaluated immediately."""
        with self._lock:
            record, audit = self.store.rollback_loop_baseline(
                pod_id=pod_id,
                loop_id=loop_id,
                target_version=target_version,
                expected_version=expected_version,
                operator=operator,
                reason=reason,
            )
            report = self.calibration_guard.sync_baseline(record)
            self._latest_calibration[(pod_id, loop_id)] = report
            return {
                "baseline": record.to_dict(),
                "rollback_audit": audit.to_dict(),
                "calibration_warning": report.to_dict(),
            }

    def get_loop_calibration_warning(self, pod_id: str, loop_id: str) -> dict[str, Any]:
        """Read the current recalibration warning for one coolant loop."""
        with self._lock:
            record = self.store.get_active_loop_baseline(pod_id, loop_id)
            if record is None:
                return {
                    "pod_id": pod_id,
                    "loop_id": loop_id,
                    "baseline_version": 0,
                    "warning_level": "OK",
                    "needs_recalibration": False,
                    "channels": {},
                    "observed_sample_count": 0,
                }
            if self.calibration_guard.active_version(pod_id, loop_id) != record.baseline_version:
                report = self.calibration_guard.sync_baseline(record)
            else:
                report = self.calibration_guard.report(pod_id, loop_id)
            self._latest_calibration[(pod_id, loop_id)] = report
            return report.to_dict()

    def replace_dead_probe(
        self,
        pod_id: str,
        rack_id: str,
        channel: str,
        operator: str = "field-tech",
        expected_version: int | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            record, invalidated = self.store.replace_probe_and_bump_version(
                pod_id=pod_id,
                rack_id=rack_id,
                channel=channel,
                operator=operator,
                expected_version=expected_version,
            )
            self._sync_pod_modules(pod_id, record)
            return {
                "baseline": record.to_dict(),
                "cleared_probe": {"pod_id": pod_id, "rack_id": rack_id, "channel": channel},
                "invalidated_decisions": invalidated,
            }

    def ingest_telemetry(
        self,
        pod_id: str,
        frames: list[dict[str, Any]],
        flush: bool = True,
    ) -> dict[str, Any]:
        """Process one or more raw telemetry frames across the full 8-module pipeline."""
        with self._lock:
            normalized_inputs: list[dict[str, Any]] = []
            first_loop = "default-loop"
            for item in frames:
                copy_item = dict(item)
                copy_item.setdefault("pod_id", pod_id)
                if copy_item.get("loop_id"):
                    first_loop = str(copy_item["loop_id"])
                normalized_inputs.append(copy_item)

            active_baseline = self._ensure_pod_baseline(pod_id, loop_id=first_loop)
            batch = self.ingestor.ingest_batch(normalized_inputs, flush=flush)

            decisions_out: list[dict[str, Any]] = []
            calibration_out: dict[str, dict[str, Any]] = {}
            newly_quarantined_total: list[dict[str, Any]] = []
            engine = self._moments(pod_id)

            for frame in batch.accepted:
                # Loop-scoped calibration warning is isolated per (pod, loop) and
                # pinned to that loop's own active calibration version.
                self._ensure_loop_calibration(frame.pod_id, frame.loop_id)
                dead_assess = self.dead_probe_guard.evaluate(frame)
                for ch in dead_assess.newly_quarantined:
                    diag = dead_assess.diagnostics[ch]
                    q_rec = self.store.upsert_quarantine(
                        pod_id=frame.pod_id,
                        rack_id=frame.rack_id,
                        channel=ch,
                        baseline_version=active_baseline.baseline_version,
                        reason=diag.reason,
                        stuck_value=diag.stuck_value,
                        status="ACTIVE",
                    )
                    newly_quarantined_total.append(q_rec.to_dict())

                healthy_numeric = {
                    ch: val
                    for ch, val in frame.valid_numeric_values().items()
                    if ch not in dead_assess.dead_channels
                }
                energy_val = (
                    frame.cumulative_energy_kwh
                    if frame.energy_quality is ChannelQuality.VALID
                    else None
                )
                engine.update(healthy_numeric, cumulative_energy_kwh=energy_val)

                calibration_report = self.calibration_guard.evaluate(
                    frame,
                    excluded_channels=dead_assess.dead_channels,
                )
                calibration_out[frame.loop_id] = calibration_report.to_dict()
                self._latest_calibration[(frame.pod_id, frame.loop_id)] = calibration_report

                norm_frame = self.normalizer.normalize(
                    frame,
                    excluded_channels=dead_assess.dead_channels,
                )
                drift_report = self.drift_monitor.observe(
                    frame.pod_id,
                    healthy_numeric,
                    excluded_channels=dead_assess.dead_channels,
                )
                anomaly = self.anomaly_scorer.score(
                    norm_frame,
                    dead_assess,
                    moments=engine.snapshot(),
                )
                decision = self.cap_arbiter.evaluate(anomaly, drift_report, dead_assess)
                ledger_rec = self.cap_arbiter.to_ledger_record(decision)
                _, inserted = self.store.record_throttle_decision(ledger_rec)

                self._latest_dead[pod_id] = dead_assess
                self._latest_drift[pod_id] = drift_report
                self._latest_anomaly[pod_id] = anomaly
                self._latest_decision[pod_id] = decision
                decisions_out.append(
                    {
                        "event_id": frame.event_id,
                        "rack_id": frame.rack_id,
                        "loop_id": frame.loop_id,
                        "action": decision.action.value,
                        "target_power_cap_kw": decision.target_power_cap_kw,
                        "anomaly_probability": round(anomaly.anomaly_probability, 6),
                        "anomaly_category": anomaly.category.value,
                        "drift_severity": drift_report.severity.value,
                        "dead_channels": dead_assess.dead_channels,
                        "baseline_version": decision.baseline_version,
                        "calibration_warning_level": calibration_report.warning_level.value,
                        "calibration_baseline_version": calibration_report.baseline_version,
                        "needs_recalibration": calibration_report.needs_recalibration,
                        "ledger_inserted": inserted,
                    }
                )

            return {
                "pod_id": pod_id,
                "baseline_version": active_baseline.baseline_version,
                "accepted_count": len(batch.accepted),
                "duplicate_ids": batch.duplicates,
                "dropped_late_ids": batch.dropped_late,
                "buffered_count": batch.buffered_count,
                "newly_quarantined": newly_quarantined_total,
                "calibration_warnings": calibration_out,
                "decisions": decisions_out,
            }

    def get_pod_diagnostics(self, pod_id: str) -> dict[str, Any]:
        with self._lock:
            baseline = self.store.get_active_baseline(pod_id)
            moments = self._moment_engines.get(pod_id)
            drift = self._latest_drift.get(pod_id)
            anomaly = self._latest_anomaly.get(pod_id)
            decision = self._latest_decision.get(pod_id)
            active_ledger = self.store.list_throttle_ledger(pod_id, active_only=True)
            audits = self.store.list_rollback_audits(pod_id)
            loop_warnings: list[dict[str, Any]] = []
            for _, loop_id in self.calibration_guard.known_loops(pod_id):
                record = self.store.get_active_loop_baseline(pod_id, loop_id)
                if record is None:
                    continue
                if self.calibration_guard.active_version(pod_id, loop_id) != record.baseline_version:
                    report = self.calibration_guard.sync_baseline(record)
                else:
                    report = self.calibration_guard.report(pod_id, loop_id)
                self._latest_calibration[(pod_id, loop_id)] = report
                loop_warnings.append(report.to_dict())
            return {
                "pod_id": pod_id,
                "baseline_version": baseline.baseline_version if baseline else 0,
                "baseline": baseline.to_dict() if baseline else None,
                "module_versions": {
                    "dead_probe_guard": self.dead_probe_guard.active_version(pod_id),
                    "sensor_norm": self.normalizer.active_version(pod_id),
                    "cooling_drift": self.drift_monitor.active_version(pod_id),
                    "cap_controller": self.cap_arbiter.active_version(pod_id),
                },
                "moments": moments.snapshot().to_dict() if moments else None,
                "drift": drift.to_dict() if drift else None,
                "latest_anomaly": anomaly.to_dict() if anomaly else None,
                "latest_decision": decision.to_dict() if decision else None,
                "calibration_warnings": loop_warnings,
                "active_throttle_count": len(active_ledger),
                "rollback_audit_count": len(audits),
            }

    def get_pod_dead_probes(self, pod_id: str, active_only: bool = True) -> dict[str, Any]:
        with self._lock:
            baseline = self.store.get_active_baseline(pod_id)
            records = self.store.list_quarantines(pod_id, active_only=active_only)
            latest_dead = self._latest_dead.get(pod_id)
            return {
                "pod_id": pod_id,
                "baseline_version": baseline.baseline_version if baseline else 0,
                "quarantined_count": len(records),
                "dead_probes": [r.to_dict() for r in records],
                "latest_fallback_values": (
                    latest_dead.fallback_values if latest_dead is not None else {}
                ),
            }

    def run_demo(self) -> dict[str, Any]:
        """Execute an end-to-end liquid cooling scenario with probe replacement and rollback."""
        fixture_path = Path(__file__).resolve().parents[2] / "fixtures" / "sample_workload.json"
        if fixture_path.is_file():
            fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
        else:
            fixture = {
                "pod_id": "pod-lc-01",
                "loop_id": "cdu-loop-a",
                "baseline": {
                    "pod_id": "pod-lc-01",
                    "loop_id": "cdu-loop-a",
                    "channel_means": DEFAULT_BASELINE_MEANS,
                    "channel_stds": DEFAULT_BASELINE_STDS,
                    "operator": "thermal-ops",
                },
                "samples": [],
            }
        pod_id = str(fixture["pod_id"])
        base = fixture["baseline"]
        pub_v1 = self.publish_baseline(
            pod_id=pod_id,
            loop_id=str(base.get("loop_id", "cdu-loop-a")),
            channel_means=base["channel_means"],
            channel_stds=base["channel_stds"],
            operator=str(base.get("operator", "thermal-ops")),
        )
        ingest_res = self.ingest_telemetry(pod_id, list(fixture.get("samples", [])), flush=True)
        replace_res = self.replace_dead_probe(
            pod_id=pod_id,
            rack_id="rack-02",
            channel="inlet_temp_c",
            operator="field-tech",
            expected_version=pub_v1["baseline"]["baseline_version"],
        )
        rollback_res = self.rollback_baseline(
            pod_id=pod_id,
            target_version=1,
            expected_version=replace_res["baseline"]["baseline_version"],
            operator="thermal-ops",
            reason="demo_restore_v1",
        )
        return {
            "status": "ok",
            "pod_id": pod_id,
            "published_v1": pub_v1,
            "ingest_summary": ingest_res,
            "probe_replacement": replace_res,
            "rollback": rollback_res,
            "diagnostics": self.get_pod_diagnostics(pod_id),
            "dead_probes": self.get_pod_dead_probes(pod_id, active_only=False),
        }

    def run_bench(self, items: int = 1500) -> dict[str, Any]:
        """Run scaled workload benchmark measuring throughput, P95 latency, and peak memory."""
        pod_id = "pod-bench-01"
        self.publish_baseline(
            pod_id=pod_id,
            loop_id="loop-bench",
            channel_means=DEFAULT_BASELINE_MEANS,
            channel_stds=DEFAULT_BASELINE_STDS,
            operator="bench",
        )
        base_ts = 1733700000.0
        workload: list[dict[str, Any]] = []
        for i in range(items):
            alt_unit = i % 3 == 0
            inlet_c = 26.0 + (i % 7) * 0.12
            outlet_c = inlet_c + 8.5 + (i % 5) * 0.18
            flow_lpm = 62.0 + ((i % 9) - 4) * 0.45
            it_kw = 36.0 + ((i % 11) - 5) * 0.35
            fac_kw = it_kw * (1.14 + (0.18 if i % 97 == 0 else 0.0))
            workload.append(
                {
                    "event_id": f"bench-{i:06d}",
                    "pod_id": pod_id,
                    "rack_id": f"rack-{i % 8:02d}",
                    "loop_id": "loop-bench",
                    "ts": base_ts + i * 0.5,
                    "inlet_temp": inlet_c + 273.15 if alt_unit else inlet_c,
                    "outlet_temp": outlet_c + 273.15 if alt_unit else outlet_c,
                    "temp_unit": "K" if alt_unit else "C",
                    "coolant_flow": flow_lpm * 0.06 if alt_unit else flow_lpm,
                    "flow_unit": "m3/h" if alt_unit else "L/min",
                    "it_power": it_kw * 1000.0 if alt_unit else it_kw,
                    "facility_power": fac_kw * 1000.0 if alt_unit else fac_kw,
                    "power_unit": "W" if alt_unit else "kW",
                    "cumulative_energy_kwh": 1e12 + i * 0.25,
                    "probe_flags": {},
                }
            )
        harness = BenchmarkHarness()
        metrics = harness.run(
            workload,
            lambda frame: self.ingest_telemetry(pod_id, [frame], flush=True),
        )
        return {
            "status": "ok",
            "pod_id": pod_id,
            "metrics": metrics.to_dict(),
            "ingestor_buffered": self.ingestor.buffered_size(),
            "ingestor_dedup_cache": self.ingestor.dedup_cache_size(),
        }

    def run_fuzz(self, seed: int = 42) -> dict[str, Any]:
        """Execute adversarial telemetry scenarios and verify numerical and state invariants."""
        generator = FuzzWorkloadGenerator(seed=seed)
        suite = generator.generate_suite()
        scenario_reports: list[dict[str, Any]] = []
        total_quarantines = 0
        total_duplicates = 0
        all_passed = True

        for spec in suite:
            pod_id = str(spec.frames[0]["pod_id"])
            loop_id = str(spec.frames[0].get("loop_id", "loop-fuzz"))
            self.publish_baseline(
                pod_id=pod_id,
                loop_id=loop_id,
                channel_means=DEFAULT_BASELINE_MEANS,
                channel_stds=DEFAULT_BASELINE_STDS,
                operator="fuzz",
            )
            res = self.ingest_telemetry(pod_id, spec.frames, flush=True)
            diag = self.get_pod_diagnostics(pod_id)
            dead = self.get_pod_dead_probes(pod_id, active_only=True)
            total_quarantines += dead["quarantined_count"]
            total_duplicates += len(res["duplicate_ids"])

            checks: dict[str, bool] = {}
            probs = [d["anomaly_probability"] for d in res["decisions"]]
            checks["all_probabilities_bounded_finite"] = all(
                math.isfinite(p) and 0.0 <= p <= 1.0 for p in probs
            )
            drift_val = diag["drift"]["overall_drift"] if diag["drift"] else 0.0
            checks["finite_drift"] = math.isfinite(drift_val) and 0.0 <= drift_val <= 1.0

            if spec.scenario_name == "dead_sensor_with_runaway":
                checks["dead_probe_quarantined"] = dead["quarantined_count"] >= 1
                checks["runaway_action_triggered"] = any(
                    d["action"] in (CapAction.THROTTLE_RACK.value, CapAction.ISOLATE_CDU.value)
                    for d in res["decisions"]
                )
            elif spec.scenario_name == "huge_energy_offset":
                ec = diag["moments"]["energy_counter"] if diag["moments"] else None
                checks["huge_offset_positive_variance"] = (
                    ec is not None
                    and math.isfinite(ec["sample_variance"])
                    and ec["sample_variance"] > 0.0
                )
            elif spec.scenario_name == "permuted_duplicates":
                checks["duplicates_filtered"] = len(res["duplicate_ids"]) >= 4

            passed = all(checks.values())
            if not passed:
                all_passed = False
            scenario_reports.append(
                {
                    "scenario": spec.scenario_name,
                    "frames_submitted": len(spec.frames),
                    "accepted": res["accepted_count"],
                    "duplicates_filtered": len(res["duplicate_ids"]),
                    "quarantined_probes": dead["quarantined_count"],
                    "checks": checks,
                    "passed": passed,
                }
            )

        return {
            "status": "ok" if all_passed else "failed",
            "seed": seed,
            "all_passed": all_passed,
            "total_quarantines": total_quarantines,
            "total_duplicates_filtered": total_duplicates,
            "error_codes_observed": [],
            "scenarios": scenario_reports,
        }
