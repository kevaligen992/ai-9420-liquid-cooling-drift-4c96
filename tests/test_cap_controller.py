"""Unit tests for cap_controller arbitration, hysteresis, and version checks."""

from __future__ import annotations

import unittest

from liquid_cooling_pue.anomaly_scorer.contracts import (
    AnomalyAssessment,
    AnomalyCategory,
)
from liquid_cooling_pue.cap_controller import (
    CapAction,
    CapControllerConfig,
    ControllerError,
    ControllerErrorCode,
    RackCapArbiter,
)
from liquid_cooling_pue.cooling_drift.contracts import (
    CoolingDriftReport,
    DriftSeverity,
)
from liquid_cooling_pue.dead_probe_guard.contracts import DeadProbeAssessment


class TestCapController(unittest.TestCase):
    def _anomaly(
        self,
        prob: float,
        category: AnomalyCategory = AnomalyCategory.NOMINAL,
        version: int = 1,
        ambient: bool = False,
        runaway: bool = False,
        outlet_temp: float | None = 35.0,
        event_id: str = "e1",
    ) -> AnomalyAssessment:
        return AnomalyAssessment(
            event_id=event_id,
            pod_id="pod-1",
            rack_id="rack-1",
            baseline_version=version,
            anomaly_probability=prob,
            ood_distance=prob * 5.0,
            category=category,
            ambient_shift_detected=ambient,
            thermal_runaway_detected=runaway,
            outlet_temp_c=outlet_temp,
        )

    def _drift(
        self,
        val: float = 0.05,
        severity: DriftSeverity = DriftSeverity.STABLE,
        version: int = 1,
    ) -> CoolingDriftReport:
        return CoolingDriftReport(
            pod_id="pod-1",
            baseline_version=version,
            overall_drift=val,
            severity=severity,
        )

    def _dead(self, quorum_met: bool = True, dead_channels: list[str] | None = None) -> DeadProbeAssessment:
        return DeadProbeAssessment(
            event_id="e1",
            pod_id="pod-1",
            rack_id="rack-1",
            loop_id="loop-1",
            baseline_version=1,
            dead_channels=dead_channels or [],
            healthy_channels=["pue", "delta_t_c"],
            quorum_met=quorum_met,
        )

    def test_nominal_and_ambient_shift_avoid_unnecessary_throttling(self) -> None:
        arbiter = RackCapArbiter()
        arbiter.sync_baseline_version("pod-1", 1)
        d_nom = arbiter.evaluate(
            self._anomaly(0.20, AnomalyCategory.NOMINAL),
            self._drift(),
            self._dead(),
        )
        self.assertEqual(d_nom.action, CapAction.NOMINAL)
        self.assertEqual(d_nom.target_power_cap_kw, arbiter.config.default_rack_cap_kw)

        d_amb = arbiter.evaluate(
            self._anomaly(0.30, AnomalyCategory.AMBIENT_SHIFT, ambient=True, outlet_temp=40.0),
            self._drift(),
            self._dead(),
        )
        self.assertEqual(d_amb.action, CapAction.NOMINAL)
        self.assertFalse(d_amb.cdu_isolation_requested)

    def test_pue_degradation_triggers_throttle_rack(self) -> None:
        arbiter = RackCapArbiter()
        arbiter.sync_baseline_version("pod-1", 1)
        dec = arbiter.evaluate(
            self._anomaly(0.84, AnomalyCategory.PUE_DEGRADATION, outlet_temp=44.0),
            self._drift(0.22, DriftSeverity.ADVISORY),
            self._dead(),
        )
        self.assertEqual(dec.action, CapAction.THROTTLE_RACK)
        self.assertLess(dec.target_power_cap_kw, arbiter.config.default_rack_cap_kw)
        self.assertFalse(dec.cdu_isolation_requested)

    def test_thermal_runaway_or_outlet_limit_triggers_isolate_cdu(self) -> None:
        arbiter = RackCapArbiter()
        arbiter.sync_baseline_version("pod-1", 1)
        dec = arbiter.evaluate(
            self._anomaly(0.95, AnomalyCategory.THERMAL_RUNAWAY, runaway=True, outlet_temp=54.0),
            self._drift(),
            self._dead(quorum_met=False, dead_channels=["coolant_flow_lpm"]),
        )
        self.assertEqual(dec.action, CapAction.ISOLATE_CDU)
        self.assertTrue(dec.cdu_isolation_requested)
        self.assertLess(dec.target_power_cap_kw, arbiter.config.default_rack_cap_kw * 0.5)

    def test_hysteresis_prevents_chatter_during_recovery(self) -> None:
        arbiter = RackCapArbiter(
            config=CapControllerConfig(throttle_score_threshold=0.78, hysteresis_margin=0.06)
        )
        arbiter.sync_baseline_version("pod-1", 1)
        d1 = arbiter.evaluate(
            self._anomaly(0.82, AnomalyCategory.PUE_DEGRADATION, event_id="h1"),
            self._drift(),
            self._dead(),
        )
        self.assertEqual(d1.action, CapAction.THROTTLE_RACK)

        # Slightly below 0.78 but above 0.72 -> hysteresis holds THROTTLE_RACK.
        d2 = arbiter.evaluate(
            self._anomaly(0.75, AnomalyCategory.PUE_DEGRADATION, event_id="h2"),
            self._drift(),
            self._dead(),
        )
        self.assertEqual(d2.action, CapAction.THROTTLE_RACK)

        # Well below hysteresis band -> releases back to NOMINAL.
        d3 = arbiter.evaluate(
            self._anomaly(0.40, AnomalyCategory.NOMINAL, event_id="h3"),
            self._drift(),
            self._dead(),
        )
        self.assertEqual(d3.action, CapAction.NOMINAL)

    def test_stale_baseline_version_rejected_with_typed_error(self) -> None:
        arbiter = RackCapArbiter()
        arbiter.sync_baseline_version("pod-1", 3)
        with self.assertRaises(ControllerError) as ctx:
            arbiter.evaluate(
                self._anomaly(0.85, AnomalyCategory.PUE_DEGRADATION, version=2),
                self._drift(version=2),
                self._dead(),
            )
        self.assertEqual(ctx.exception.code, ControllerErrorCode.ERR_STALE_BASELINE_VERSION)

    def test_baseline_version_bump_clears_stale_hysteresis(self) -> None:
        arbiter = RackCapArbiter()
        arbiter.sync_baseline_version("pod-1", 1)
        arbiter.evaluate(
            self._anomaly(0.85, AnomalyCategory.PUE_DEGRADATION, version=1),
            self._drift(version=1),
            self._dead(),
        )
        self.assertEqual(arbiter.current_action("pod-1", "rack-1"), CapAction.THROTTLE_RACK)
        cleared = arbiter.sync_baseline_version("pod-1", 2)
        self.assertEqual(cleared, 1)
        self.assertEqual(arbiter.current_action("pod-1", "rack-1"), CapAction.NOMINAL)

    def test_degraded_quorum_without_runaway_issues_advisory(self) -> None:
        arbiter = RackCapArbiter()
        arbiter.sync_baseline_version("pod-1", 1)
        dec = arbiter.evaluate(
            self._anomaly(0.45, AnomalyCategory.SENSOR_DEGRADED, outlet_temp=34.0),
            self._drift(),
            self._dead(quorum_met=False, dead_channels=["inlet_temp_c", "coolant_flow_lpm"]),
        )
        self.assertEqual(dec.action, CapAction.ADVISORY)
        self.assertEqual(dec.target_power_cap_kw, arbiter.config.default_rack_cap_kw)


if __name__ == "__main__":
    unittest.main()
