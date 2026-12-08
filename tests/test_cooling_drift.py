"""Unit tests for cooling_drift empty-bin smoothing and constant-load night windows."""

from __future__ import annotations

import math
import unittest

from liquid_cooling_pue.cooling_drift import (
    CoolingDriftMonitor,
    DriftConfig,
    DriftSeverity,
)
from liquid_cooling_pue.dc_state_db.contracts import CoolingBaselineRecord


class TestCoolingDrift(unittest.TestCase):
    def _baseline(self, version: int = 1, pue_mean: float = 1.14) -> CoolingBaselineRecord:
        return CoolingBaselineRecord(
            pod_id="pod-1",
            loop_id="loop-1",
            baseline_version=version,
            channel_means={"pue": pue_mean, "delta_t_c": 8.5, "coolant_flow_lpm": 62.0},
            channel_stds={"pue": 0.025, "delta_t_c": 0.9, "coolant_flow_lpm": 3.0},
            operator="ops",
            created_at=1.0,
        )

    def test_empty_histogram_bins_no_log_zero_or_nan(self) -> None:
        mon = CoolingDriftMonitor(config=DriftConfig(histogram_bins=16, smoothing_alpha=0.5))
        ref = [1.12, 1.13, 1.14, 1.14, 1.15, 1.13]
        cur = [1.45, 1.46, 1.47, 1.46, 1.48, 1.47]  # Disjoint ranges leave many empty bins
        snap = mon.compare_windows(ref, cur, channel="pue")
        self.assertGreater(snap.empty_bin_count, 0)
        self.assertTrue(math.isfinite(snap.js_divergence))
        self.assertTrue(math.isfinite(snap.psi))
        self.assertGreater(snap.js_divergence, 0.35)
        self.assertLessEqual(snap.js_divergence, 1.0)

    def test_constant_night_window_identical_returns_zero_drift(self) -> None:
        mon = CoolingDriftMonitor()
        ref = [1.14] * 24
        cur = [1.14] * 24
        snap = mon.compare_windows(ref, cur, channel="pue")
        self.assertTrue(snap.is_constant_window)
        self.assertEqual(snap.js_divergence, 0.0)
        self.assertEqual(snap.psi, 0.0)
        self.assertEqual(snap.mean_shift_sigma, 0.0)

    def test_constant_step_shift_night_window_detects_positive_drift(self) -> None:
        mon = CoolingDriftMonitor()
        ref = [1.14] * 16
        cur = [1.34] * 16
        snap = mon.compare_windows(ref, cur, channel="pue", scale_hint=0.025)
        self.assertTrue(snap.is_constant_window)
        self.assertTrue(math.isfinite(snap.js_divergence))
        self.assertGreater(snap.js_divergence, 0.25)
        self.assertLessEqual(snap.js_divergence, 1.0)

    def test_genuine_pue_distribution_shift_triggers_critical_drift(self) -> None:
        mon = CoolingDriftMonitor(
            config=DriftConfig(
                window_size=32,
                histogram_bins=12,
                advisory_drift_threshold=0.18,
                critical_drift_threshold=0.35,
                min_samples_for_drift=6,
            )
        )
        mon.sync_baseline(self._baseline(1))
        report = None
        for i in range(18):
            report = mon.observe(
                "pod-1",
                {
                    "pue": 1.33 + (i % 4) * 0.015,
                    "delta_t_c": 14.5 + (i % 3) * 0.4,
                    "coolant_flow_lpm": 48.0 + (i % 4) * 0.5,
                },
            )
        assert report is not None
        self.assertEqual(report.severity, DriftSeverity.CRITICAL)
        self.assertGreaterEqual(report.overall_drift, 0.35)

    def test_excluded_dead_channel_ignored_by_drift_monitor(self) -> None:
        mon = CoolingDriftMonitor()
        mon.sync_baseline(self._baseline(1))
        for i in range(10):
            report = mon.observe(
                "pod-1",
                {
                    "pue": 1.14 + (i % 3) * 0.005,
                    "delta_t_c": 8.5 + (i % 3) * 0.1,
                    "coolant_flow_lpm": 5.0,  # would look like huge drift if not excluded
                },
                excluded_channels=["coolant_flow_lpm"],
            )
        self.assertEqual(report.channels["coolant_flow_lpm"].current_count, 0)
        self.assertEqual(report.severity, DriftSeverity.STABLE)

    def test_baseline_version_sync_resets_drift_windows(self) -> None:
        mon = CoolingDriftMonitor()
        mon.sync_baseline(self._baseline(1))
        for _ in range(10):
            mon.observe("pod-1", {"pue": 1.38, "delta_t_c": 15.0, "coolant_flow_lpm": 45.0})
        self.assertEqual(mon.report("pod-1").severity, DriftSeverity.CRITICAL)

        mon.sync_baseline(self._baseline(2, pue_mean=1.35))
        self.assertEqual(mon.active_version("pod-1"), 2)
        reset_report = mon.report("pod-1")
        self.assertEqual(reset_report.window_fill, 0)
        self.assertEqual(reset_report.severity, DriftSeverity.STABLE)

    def test_symmetric_js_divergence_bounded_in_unit_interval(self) -> None:
        mon = CoolingDriftMonitor()
        a = [1.10 + i * 0.01 for i in range(12)]
        b = [1.16 + i * 0.01 for i in range(12)]
        s_ab = mon.compare_windows(a, b, channel="pue")
        s_ba = mon.compare_windows(b, a, channel="pue")
        self.assertAlmostEqual(s_ab.js_divergence, s_ba.js_divergence, places=9)
        self.assertGreaterEqual(s_ab.js_divergence, 0.0)
        self.assertLessEqual(s_ab.js_divergence, 1.0)


if __name__ == "__main__":
    unittest.main()
