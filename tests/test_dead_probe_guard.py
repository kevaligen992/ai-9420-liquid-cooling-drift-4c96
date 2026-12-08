"""Unit tests for dead_probe_guard flatline detection, quarantine, and fallback estimation."""

from __future__ import annotations

import unittest

from liquid_cooling_pue.dc_state_db.contracts import (
    CoolingBaselineRecord,
    QuarantineRecord,
)
from liquid_cooling_pue.dead_probe_guard import (
    DeadProbeConfig,
    DeadProbeGuard,
    ProbeHealthStatus,
)
from liquid_cooling_pue.rack_telemetry import RawTelemetryFrame, UnitHarmonizer


class TestDeadProbeGuard(unittest.TestCase):
    def _baseline(self, version: int = 1) -> CoolingBaselineRecord:
        return CoolingBaselineRecord(
            pod_id="pod-1",
            loop_id="loop-a",
            baseline_version=version,
            channel_means={
                "inlet_temp_c": 26.0,
                "outlet_temp_c": 34.5,
                "delta_t_c": 8.5,
                "coolant_flow_lpm": 62.0,
                "pue": 1.14,
            },
            channel_stds={"coolant_flow_lpm": 3.0, "delta_t_c": 0.9, "pue": 0.025},
            operator="ops",
            created_at=1.0,
        )

    def test_consecutive_flatline_triggers_quarantine(self) -> None:
        harm = UnitHarmonizer()
        guard = DeadProbeGuard(
            config=DeadProbeConfig(min_window_samples=5, max_consecutive_identical=5)
        )
        guard.sync_pod_state(self._baseline(1))
        last_assess = None
        for i in range(6):
            frame = harm.harmonize(
                RawTelemetryFrame(
                    event_id=f"f-{i}",
                    pod_id="pod-1",
                    rack_id="rack-1",
                    loop_id="loop-a",
                    ts=100.0 + i,
                    inlet_temp=26.0 + i * 0.1,
                    outlet_temp=34.5 + i * 0.2,
                    coolant_flow=60.0,  # stuck flatline
                    it_power=36.0 + i * 0.3,
                    facility_power=(36.0 + i * 0.3) * 1.14,
                )
            )
            last_assess = guard.evaluate(frame)
        assert last_assess is not None
        self.assertIn("coolant_flow_lpm", last_assess.dead_channels)
        self.assertNotIn("coolant_flow_lpm", last_assess.healthy_channels)
        self.assertEqual(
            last_assess.diagnostics["coolant_flow_lpm"].status,
            ProbeHealthStatus.QUARANTINED_DEAD,
        )

    def test_hardware_probe_stuck_flag_quarantined_immediately(self) -> None:
        harm = UnitHarmonizer()
        guard = DeadProbeGuard()
        guard.sync_pod_state(self._baseline(1))
        frame = harm.harmonize(
            RawTelemetryFrame(
                event_id="hw-1",
                pod_id="pod-1",
                rack_id="rack-2",
                loop_id="loop-a",
                ts=200.0,
                inlet_temp=26.0,
                outlet_temp=35.0,
                coolant_flow=59.0,
                it_power=35.0,
                facility_power=40.0,
                probe_flags={"coolant_flow_lpm": "STUCK"},
            )
        )
        assess = guard.evaluate(frame)
        self.assertIn("coolant_flow_lpm", assess.dead_channels)
        self.assertIn("coolant_flow_lpm", assess.newly_quarantined)

    def test_zero_load_maintenance_not_flagged_as_dead_probe(self) -> None:
        harm = UnitHarmonizer()
        guard = DeadProbeGuard(
            config=DeadProbeConfig(min_window_samples=4, max_consecutive_identical=4)
        )
        guard.sync_pod_state(self._baseline(1))
        for i in range(8):
            frame = harm.harmonize(
                RawTelemetryFrame(
                    event_id=f"zl-{i}",
                    pod_id="pod-1",
                    rack_id="rack-maint",
                    loop_id="loop-a",
                    ts=300.0 + i,
                    inlet_temp=25.0 + i * 0.05,
                    outlet_temp=26.0 + i * 0.07,
                    coolant_flow=50.0 + i * 0.2,
                    it_power=0.0,
                    facility_power=1.2 + i * 0.01,
                )
            )
            assess = guard.evaluate(frame)
            self.assertNotIn("it_power_kw", assess.dead_channels)
            self.assertNotIn("pue", assess.dead_channels)

    def test_redundant_peer_median_fallback_resists_outlier(self) -> None:
        harm = UnitHarmonizer()
        guard = DeadProbeGuard()
        guard.sync_pod_state(self._baseline(1))
        # Seed three healthy peer racks (one outlier at 120.0, two near 63.0).
        for r_id, flow_val in [("rack-p1", 62.5), ("rack-p2", 63.5), ("rack-p3", 120.0)]:
            guard.evaluate(
                harm.harmonize(
                    RawTelemetryFrame(
                        event_id=f"peer-{r_id}",
                        pod_id="pod-1",
                        rack_id=r_id,
                        loop_id="loop-a",
                        ts=400.0,
                        inlet_temp=26.0,
                        outlet_temp=34.5,
                        coolant_flow=flow_val,
                        it_power=36.0,
                        facility_power=41.0,
                    )
                )
            )
        target = harm.harmonize(
            RawTelemetryFrame(
                event_id="target-dead",
                pod_id="pod-1",
                rack_id="rack-target",
                loop_id="loop-a",
                ts=401.0,
                inlet_temp=26.1,
                outlet_temp=34.8,
                coolant_flow=10.0,
                it_power=36.5,
                facility_power=41.6,
                probe_flags={"coolant_flow_lpm": "STUCK"},
            )
        )
        assess = guard.evaluate(target)
        self.assertAlmostEqual(assess.fallback_values["coolant_flow_lpm"], 63.5, places=6)
        self.assertEqual(
            assess.diagnostics["coolant_flow_lpm"].fallback_source,
            "loop_peer_median",
        )

    def test_thermal_runaway_not_masked_when_other_probe_dead(self) -> None:
        harm = UnitHarmonizer()
        guard = DeadProbeGuard(
            config=DeadProbeConfig(min_window_samples=4, max_consecutive_identical=4)
        )
        guard.sync_pod_state(self._baseline(1))
        for i in range(6):
            frame = harm.harmonize(
                RawTelemetryFrame(
                    event_id=f"run-{i}",
                    pod_id="pod-1",
                    rack_id="rack-hot",
                    loop_id="loop-a",
                    ts=500.0 + i,
                    inlet_temp=26.0 + i * 0.05,
                    outlet_temp=34.5 + i * 3.5,
                    coolant_flow=60.0,  # dead flow probe
                    it_power=37.0 + i * 0.2,
                    facility_power=(37.0 + i * 0.2) * (1.14 + i * 0.06),
                )
            )
            assess = guard.evaluate(frame)
        self.assertIn("coolant_flow_lpm", assess.dead_channels)
        self.assertIn("outlet_temp_c", assess.healthy_channels)
        self.assertIn("delta_t_c", assess.healthy_channels)
        self.assertIn("pue", assess.healthy_channels)

    def test_baseline_version_bump_clears_replaced_probe_quarantine(self) -> None:
        harm = UnitHarmonizer()
        guard = DeadProbeGuard()
        guard.sync_pod_state(
            self._baseline(1),
            quarantines=[
                QuarantineRecord(
                    pod_id="pod-1",
                    rack_id="rack-1",
                    channel="coolant_flow_lpm",
                    baseline_version=1,
                    status="ACTIVE",
                    reason="flatline",
                    stuck_value=60.0,
                    updated_at=1.0,
                )
            ],
        )
        f1 = harm.harmonize(
            RawTelemetryFrame(
                event_id="q1",
                pod_id="pod-1",
                rack_id="rack-1",
                loop_id="loop-a",
                ts=600.0,
                inlet_temp=26.0,
                outlet_temp=34.5,
                coolant_flow=61.5,
                it_power=36.0,
                facility_power=41.0,
            )
        )
        self.assertIn("coolant_flow_lpm", guard.evaluate(f1).dead_channels)

        guard.sync_pod_state(
            self._baseline(2),
            quarantines=[
                QuarantineRecord(
                    pod_id="pod-1",
                    rack_id="rack-1",
                    channel="coolant_flow_lpm",
                    baseline_version=2,
                    status="CLEARED",
                    reason="probe_replaced",
                    stuck_value=None,
                    updated_at=2.0,
                )
            ],
        )
        self.assertEqual(guard.active_version("pod-1"), 2)
        self.assertNotIn("coolant_flow_lpm", guard.evaluate(f1).dead_channels)

    def test_quorum_degradation_reported_when_majority_probes_dead(self) -> None:
        harm = UnitHarmonizer()
        guard = DeadProbeGuard(config=DeadProbeConfig(min_healthy_channel_ratio=0.6))
        guard.sync_pod_state(self._baseline(1))
        frame = harm.harmonize(
            RawTelemetryFrame(
                event_id="blind-1",
                pod_id="pod-1",
                rack_id="rack-blind",
                loop_id="loop-a",
                ts=700.0,
                inlet_temp=26.0,
                outlet_temp=34.0,
                coolant_flow=60.0,
                it_power=36.0,
                facility_power=41.0,
                probe_flags={
                    "inlet_temp_c": "STUCK",
                    "outlet_temp_c": "STUCK",
                    "coolant_flow_lpm": "STUCK",
                    "it_power_kw": "STUCK",
                },
            )
        )
        assess = guard.evaluate(frame)
        self.assertFalse(assess.quorum_met)
        self.assertLess(assess.healthy_ratio, 0.6)


if __name__ == "__main__":
    unittest.main()
