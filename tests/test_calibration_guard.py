"""Unit tests for per-loop calibration warning guards.

Covers the five operational requirements:
spike-robust raise/clear, fast sustained-drift confirmation, per-loop version
isolation, and immediate re-evaluation of retained readings after rollback.
"""

from __future__ import annotations

import math
import unittest

from liquid_cooling_pue.calibration_guard import (
    CalibrationError,
    CalibrationErrorCode,
    CalibrationGuard,
    CalibrationGuardConfig,
    CalibrationWarningLevel,
)
from liquid_cooling_pue.dc_state_db.contracts import CoolingBaselineRecord
from liquid_cooling_pue.rack_telemetry import RawTelemetryFrame, UnitHarmonizer

MEANS = {
    "inlet_temp_c": 26.0,
    "outlet_temp_c": 34.5,
    "delta_t_c": 8.5,
    "coolant_flow_lpm": 62.0,
    "it_power_kw": 36.0,
    "facility_power_kw": 41.04,
    "pue": 1.14,
}
STDS = {
    "inlet_temp_c": 1.2,
    "outlet_temp_c": 1.5,
    "delta_t_c": 0.9,
    "coolant_flow_lpm": 3.5,
    "it_power_kw": 4.0,
    "facility_power_kw": 4.6,
    "pue": 0.025,
}


def _baseline(
    pod_id: str,
    loop_id: str,
    version: int,
    means: dict[str, float] | None = None,
    stds: dict[str, float] | None = None,
    source_action: str = "PUBLISH",
    parent_version: int | None = None,
) -> CoolingBaselineRecord:
    return CoolingBaselineRecord(
        pod_id=pod_id,
        loop_id=loop_id,
        baseline_version=version,
        channel_means=dict(means if means is not None else MEANS),
        channel_stds=dict(stds if stds is not None else STDS),
        operator="thermal-ops",
        created_at=1.0,
        source_action=source_action,
        parent_version=parent_version,
    )


def _frame(
    pod_id: str,
    loop_id: str,
    event_id: str,
    *,
    outlet: float = 34.5,
    inlet: float = 26.0,
    flow: float = 62.0,
    it_kw: float = 36.0,
    facility_kw: float = 41.04,
    probe_flags: dict[str, str] | None = None,
):
    return UnitHarmonizer().harmonize(
        RawTelemetryFrame(
            event_id=event_id,
            pod_id=pod_id,
            rack_id="rack-1",
            loop_id=loop_id,
            ts=1000.0 + len(event_id),
            inlet_temp=inlet,
            outlet_temp=outlet,
            coolant_flow=flow,
            it_power=it_kw,
            facility_power=facility_kw,
            probe_flags=probe_flags or {},
        )
    )


class TestCalibrationGuardConfig(unittest.TestCase):
    def test_invalid_confirmation_counts_rejected(self) -> None:
        # Validation runs when the guard binds the config (codebase convention).
        with self.assertRaises(CalibrationError) as ctx:
            CalibrationGuard(CalibrationGuardConfig(raise_confirmations=1))
        self.assertEqual(ctx.exception.code, CalibrationErrorCode.ERR_INVALID_CONFIG)
        with self.assertRaises(CalibrationError):
            CalibrationGuard(CalibrationGuardConfig(clear_confirmations=1))
        with self.assertRaises(CalibrationError):
            CalibrationGuard(CalibrationGuardConfig(deviation_z_threshold=0.0))
        with self.assertRaises(CalibrationError):
            CalibrationGuard(
                CalibrationGuardConfig(raise_confirmations=10, sample_buffer_size=4)
            )

    def test_validated_by_guard_constructor(self) -> None:
        guard = CalibrationGuard(CalibrationGuardConfig())
        self.assertEqual(guard.config.raise_confirmations, 3)


class TestSpikeRobustness(unittest.TestCase):
    def setUp(self) -> None:
        self.guard = CalibrationGuard()
        self.guard.sync_baseline(_baseline("pod-1", "loop-1", 1))

    def test_single_spike_does_not_raise_warning(self) -> None:
        # outlet 80C is >30 standard deviations away: an obvious transient spike.
        report = self.guard.evaluate(_frame("pod-1", "loop-1", "spike-1", outlet=80.0))
        self.assertIsNot(report.warning_level, CalibrationWarningLevel.RECALIBRATE)
        self.assertEqual(report.warning_level, CalibrationWarningLevel.PENDING)
        # The very next nominal sample clears the pending suspicion.
        for i in range(2, 5):
            report = self.guard.evaluate(_frame("pod-1", "loop-1", f"nom-{i}"))
        self.assertEqual(report.warning_level, CalibrationWarningLevel.OK)
        self.assertFalse(report.needs_recalibration)

    def test_intermittent_spikes_never_latch(self) -> None:
        # Alternating spike / nominal samples: deviation streak never reaches 3.
        for i in range(8):
            outlet = 80.0 if i % 2 == 0 else 34.5
            report = self.guard.evaluate(_frame("pod-1", "loop-1", f"mix-{i}", outlet=outlet))
            self.assertIsNot(report.warning_level, CalibrationWarningLevel.RECALIBRATE)

    def test_single_nominal_sample_does_not_release_active_warning(self) -> None:
        for i in range(3):
            self.guard.evaluate(_frame("pod-1", "loop-1", f"hot-{i}", outlet=43.0))
        active = self.guard.report("pod-1", "loop-1")
        self.assertEqual(active.warning_level, CalibrationWarningLevel.RECALIBRATE)

        # One nominal sample must not clear the warning.
        one_back = self.guard.evaluate(_frame("pod-1", "loop-1", "back-1"))
        self.assertEqual(one_back.warning_level, CalibrationWarningLevel.RECALIBRATE)
        # Another spike during recovery also cannot clear it.
        spike = self.guard.evaluate(_frame("pod-1", "loop-1", "spike-x", outlet=80.0))
        self.assertEqual(spike.warning_level, CalibrationWarningLevel.RECALIBRATE)
        # Only a sustained nominal run releases the warning.
        for i in range(3):
            report = self.guard.evaluate(_frame("pod-1", "loop-1", f"ok-{i}"))
        self.assertEqual(report.warning_level, CalibrationWarningLevel.OK)


class TestFastSustainedConfirmation(unittest.TestCase):
    def test_sustained_under_load_rise_confirms_in_three_samples(self) -> None:
        guard = CalibrationGuard()
        guard.sync_baseline(_baseline("pod-1", "loop-1", 1))
        r1 = guard.evaluate(_frame("pod-1", "loop-1", "rise-1", outlet=42.0))
        r2 = guard.evaluate(_frame("pod-1", "loop-1", "rise-2", outlet=42.4))
        r3 = guard.evaluate(_frame("pod-1", "loop-1", "rise-3", outlet=42.8))
        self.assertEqual(r1.warning_level, CalibrationWarningLevel.PENDING)
        self.assertEqual(r2.warning_level, CalibrationWarningLevel.PENDING)
        self.assertEqual(r3.warning_level, CalibrationWarningLevel.RECALIBRATE)
        self.assertTrue(r3.needs_recalibration)
        # Confirmation happens after 3 frames, far sooner than the 48-sample drift window.
        self.assertLessEqual(r3.observed_sample_count, 3)

    def test_worst_channel_drives_loop_level_warning(self) -> None:
        guard = CalibrationGuard()
        guard.sync_baseline(_baseline("pod-1", "loop-1", 1))
        for i in range(3):
            report = guard.evaluate(
                _frame("pod-1", "loop-1", f"f-{i}", outlet=43.0, flow=62.0)
            )
        self.assertEqual(report.warning_level, CalibrationWarningLevel.RECALIBRATE)
        channel_levels = {ch: st.warning_level for ch, st in report.channels.items()}
        self.assertEqual(channel_levels["outlet_temp_c"], CalibrationWarningLevel.RECALIBRATE)
        self.assertEqual(channel_levels["coolant_flow_lpm"], CalibrationWarningLevel.OK)


class TestLoopVersionIsolation(unittest.TestCase):
    def test_sibling_loops_keep_independent_versions_and_state(self) -> None:
        guard = CalibrationGuard()
        guard.sync_baseline(_baseline("pod-1", "loop-a", 1))
        guard.sync_baseline(_baseline("pod-1", "loop-b", 1))
        # loop-a advances to v2 with a shifted outlet reference.
        guard.sync_baseline(
            _baseline(
                "pod-1",
                "loop-a",
                2,
                means={**MEANS, "outlet_temp_c": 42.0, "delta_t_c": 16.0},
            )
        )
        self.assertEqual(guard.active_version("pod-1", "loop-a"), 2)
        self.assertEqual(guard.active_version("pod-1", "loop-b"), 1)

        report_a = guard.evaluate(_frame("pod-1", "loop-a", "a-1", outlet=42.5))
        report_b = guard.evaluate(_frame("pod-1", "loop-b", "b-1", outlet=42.5))
        self.assertEqual(report_a.baseline_version, 2)
        self.assertEqual(report_b.baseline_version, 1)
        # The same reading is near-reference on recalibrated loop-a but deviant on loop-b.
        self.assertLess(
            abs(report_a.channels["outlet_temp_c"].latest_z_score),
            abs(report_b.channels["outlet_temp_c"].latest_z_score),
        )

    def test_distinct_pods_with_same_loop_id_never_share_state(self) -> None:
        guard = CalibrationGuard()
        guard.sync_baseline(_baseline("pod-a", "loop-1", 1))
        guard.sync_baseline(_baseline("pod-b", "loop-1", 1))
        for i in range(3):
            guard.evaluate(_frame("pod-a", "loop-1", f"a-{i}", outlet=43.0))
        report_b = guard.evaluate(_frame("pod-b", "loop-1", "b-0"))
        self.assertEqual(report_b.warning_level, CalibrationWarningLevel.OK)

    def test_report_unknown_loop_raises_typed_error(self) -> None:
        guard = CalibrationGuard()
        with self.assertRaises(CalibrationError) as ctx:
            guard.report("pod-x", "loop-x")
        self.assertEqual(ctx.exception.code, CalibrationErrorCode.ERR_UNKNOWN_LOOP)


class TestRollbackReevaluation(unittest.TestCase):
    def test_sync_replays_retained_samples_against_restored_reference(self) -> None:
        guard = CalibrationGuard(CalibrationGuardConfig(sample_buffer_size=24))
        guard.sync_baseline(_baseline("pod-1", "loop-1", 1))
        for i in range(4):
            guard.evaluate(_frame("pod-1", "loop-1", f"hot-{i}", outlet=43.0))
        self.assertEqual(
            guard.report("pod-1", "loop-1").warning_level,
            CalibrationWarningLevel.RECALIBRATE,
        )

        # v2 calibration matches the sustained operating point: no new frames are
        # needed for the retained ring to be re-scored as nominal.
        shifted = {**MEANS, "outlet_temp_c": 43.0, "delta_t_c": 17.0}
        report_v2 = guard.sync_baseline(_baseline("pod-1", "loop-1", 2, means=shifted))
        self.assertEqual(report_v2.warning_level, CalibrationWarningLevel.OK)
        self.assertGreaterEqual(report_v2.observed_sample_count, 4)

        # Rollback to the v1 reference (published as monotonic v3): the retained
        # readings immediately re-warn without waiting for fresh telemetry.
        report_rb = guard.sync_baseline(
            _baseline(
                "pod-1",
                "loop-1",
                3,
                source_action="ROLLBACK",
                parent_version=1,
            )
        )
        self.assertEqual(report_rb.baseline_version, 3)
        self.assertEqual(report_rb.warning_level, CalibrationWarningLevel.RECALIBRATE)

    def test_retained_ring_is_bounded(self) -> None:
        guard = CalibrationGuard(CalibrationGuardConfig(sample_buffer_size=8))
        guard.sync_baseline(_baseline("pod-1", "loop-1", 1))
        for i in range(20):
            guard.evaluate(_frame("pod-1", "loop-1", f"f-{i:02d}"))
        report = guard.report("pod-1", "loop-1")
        for state in report.channels.values():
            self.assertLessEqual(state.sample_count, 8)


class TestChannelQualityHandling(unittest.TestCase):
    def test_stuck_missing_and_zero_load_carry_no_calibration_evidence(self) -> None:
        guard = CalibrationGuard()
        guard.sync_baseline(_baseline("pod-1", "loop-1", 1))
        # A frame where every channel is non-VALID must produce no evidence at all.
        fully_degraded = UnitHarmonizer().harmonize(
            RawTelemetryFrame(
                event_id="deg-1",
                pod_id="pod-1",
                rack_id="rack-1",
                loop_id="loop-1",
                ts=1.0,
                inlet_temp=None,
                outlet_temp=None,
                coolant_flow=60.0,
                it_power=0.0,
                facility_power=0.0,
                probe_flags={
                    "inlet_temp_c": "MISSING",
                    "outlet_temp_c": "MISSING",
                    "coolant_flow_lpm": "STUCK",
                },
            )
        )
        report = guard.evaluate(fully_degraded)
        self.assertEqual(report.warning_level, CalibrationWarningLevel.OK)
        self.assertEqual(report.observed_sample_count, 0)
        self.assertEqual(report.channels, {})

        # A later healthy frame starts evidence fresh; the earlier stuck/missing
        # readings never entered any retained ring.
        healthy = guard.evaluate(_frame("pod-1", "loop-1", "healthy-1"))
        self.assertIn("coolant_flow_lpm", healthy.channels)
        self.assertEqual(healthy.channels["coolant_flow_lpm"].sample_count, 1)

    def test_partial_stuck_channel_skipped_while_peers_keep_evaluating(self) -> None:
        guard = CalibrationGuard()
        guard.sync_baseline(_baseline("pod-1", "loop-1", 1))
        report = guard.evaluate(
            _frame(
                "pod-1", "loop-1", "part-1", flow=60.0,
                probe_flags={"coolant_flow_lpm": "STUCK"},
            )
        )
        self.assertNotIn("coolant_flow_lpm", report.channels)
        self.assertIn("outlet_temp_c", report.channels)
        self.assertEqual(report.warning_level, CalibrationWarningLevel.OK)

    def test_zero_variance_baseline_never_divides_by_zero(self) -> None:
        guard = CalibrationGuard()
        guard.sync_baseline(
            _baseline(
                "pod-1",
                "loop-1",
                1,
                means={**MEANS, "coolant_flow_lpm": 62.0},
                stds={**STDS, "coolant_flow_lpm": 0.0},
            )
        )
        report = guard.evaluate(_frame("pod-1", "loop-1", "z-1", flow=90.0))
        z = report.channels["coolant_flow_lpm"].latest_z_score
        self.assertTrue(math.isfinite(z))
        self.assertGreater(abs(z), 1.0)


if __name__ == "__main__":
    unittest.main()
