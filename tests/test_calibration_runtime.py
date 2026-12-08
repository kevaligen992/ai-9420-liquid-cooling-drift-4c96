"""Integration tests for loop calibration warnings across the full runtime."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from liquid_cooling_pue import LiquidCoolingRuntime, RuntimeConfig
from liquid_cooling_pue.calibration_guard import CalibrationWarningLevel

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


def _frame(event_id: str, loop_id: str, *, outlet: float = 34.5, inlet: float = 26.0) -> dict:
    return {
        "event_id": event_id,
        "rack_id": "rack-1",
        "loop_id": loop_id,
        "ts": 1000.0 + len(event_id),
        "inlet_temp": inlet,
        "outlet_temp": outlet,
        "coolant_flow": 62.0,
        "it_power": 36.0,
        "facility_power": 41.04,
    }


class TestRuntimeCalibration(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="cal_rt_test_")
        self.runtime = LiquidCoolingRuntime(
            RuntimeConfig.load(data_dir=Path(self._tmp.name))
        )

    def tearDown(self) -> None:
        self.runtime.close()
        self._tmp.cleanup()

    def test_ingest_emits_per_loop_calibration_fields(self) -> None:
        out = self.runtime.ingest_telemetry(
            "pod-1", [_frame("e1", "loop-a"), _frame("e2", "loop-b")]
        )
        self.assertEqual(set(out["calibration_warnings"].keys()), {"loop-a", "loop-b"})
        for decision in out["decisions"]:
            self.assertIn("calibration_warning_level", decision)
            self.assertIn("calibration_baseline_version", decision)
            self.assertFalse(decision["needs_recalibration"])

    def test_sustained_rise_warns_but_spike_does_not(self) -> None:
        # One isolated spike.
        spike = self.runtime.ingest_telemetry("pod-1", [_frame("s1", "loop-a", outlet=80.0)])
        self.assertEqual(
            spike["calibration_warnings"]["loop-a"]["warning_level"],
            CalibrationWarningLevel.PENDING.value,
        )
        # Three sustained elevated frames confirm the warning quickly.
        last = None
        for i in range(3):
            last = self.runtime.ingest_telemetry(
                "pod-1", [_frame(f"hot-{i}", "loop-a", outlet=43.0)]
            )
        self.assertEqual(
            last["calibration_warnings"]["loop-a"]["warning_level"],
            CalibrationWarningLevel.RECALIBRATE.value,
        )
        # A single nominal frame does not release it.
        one_back = self.runtime.ingest_telemetry(
            "pod-1", [_frame("back-0", "loop-a", outlet=34.5)]
        )
        self.assertEqual(
            one_back["calibration_warnings"]["loop-a"]["warning_level"],
            CalibrationWarningLevel.RECALIBRATE.value,
        )

    def test_concurrent_loop_rollouts_are_isolated(self) -> None:
        self.runtime.publish_loop_calibration("pod-1", "loop-a", MEANS, STDS)
        self.runtime.publish_loop_calibration("pod-1", "loop-b", MEANS, STDS)
        shifted_a = {**MEANS, "outlet_temp_c": 42.0, "delta_t_c": 16.0}
        self.runtime.publish_loop_calibration(
            "pod-1", "loop-a", shifted_a, STDS, expected_version=1
        )
        self.runtime.publish_loop_calibration(
            "pod-1", "loop-b", {**MEANS, "pue": 1.22}, STDS, expected_version=1
        )
        self.assertEqual(
            self.runtime.calibration_guard.active_version("pod-1", "loop-a"), 2
        )
        self.assertEqual(
            self.runtime.calibration_guard.active_version("pod-1", "loop-b"), 2
        )
        out = self.runtime.ingest_telemetry(
            "pod-1",
            [_frame("a-1", "loop-a", outlet=42.2), _frame("b-1", "loop-b", outlet=42.2)],
        )
        warnings = out["calibration_warnings"]
        # loop-a's v2 reference absorbs 42.2C; loop-b still uses the 34.5C reference.
        self.assertLess(
            abs(warnings["loop-a"]["channels"]["outlet_temp_c"]["latest_z_score"]),
            abs(warnings["loop-b"]["channels"]["outlet_temp_c"]["latest_z_score"]),
        )

    def test_rollback_reevaluates_retained_readings_immediately(self) -> None:
        self.runtime.publish_loop_calibration("pod-1", "loop-a", MEANS, STDS)
        for i in range(3):
            self.runtime.ingest_telemetry(
                "pod-1", [_frame(f"hot-{i}", "loop-a", outlet=43.0)]
            )
        before = self.runtime.get_loop_calibration_warning("pod-1", "loop-a")
        self.assertEqual(before["warning_level"], CalibrationWarningLevel.RECALIBRATE.value)

        # v2 matches the elevated operating point and clears the warning on replay.
        shifted = {**MEANS, "outlet_temp_c": 43.0, "delta_t_c": 17.0}
        v2 = self.runtime.publish_loop_calibration(
            "pod-1", "loop-a", shifted, STDS, expected_version=1
        )
        self.assertEqual(
            v2["calibration_warning"]["warning_level"],
            CalibrationWarningLevel.OK.value,
        )
        self.assertGreaterEqual(v2["calibration_warning"]["observed_sample_count"], 3)

        # Rollback to v1 (new monotonic v3) re-warns from retained readings at once.
        rb = self.runtime.rollback_loop_calibration(
            "pod-1", "loop-a", target_version=1, expected_version=2,
            reason="restore_reference",
        )
        self.assertEqual(rb["baseline"]["baseline_version"], 3)
        self.assertEqual(
            rb["calibration_warning"]["warning_level"],
            CalibrationWarningLevel.RECALIBRATE.value,
        )
        # The immediate diagnostic read reflects the restored version.
        diag_warning = self.runtime.get_loop_calibration_warning("pod-1", "loop-a")
        self.assertEqual(diag_warning["baseline_version"], 3)
        self.assertEqual(
            diag_warning["warning_level"], CalibrationWarningLevel.RECALIBRATE.value
        )

    def test_pod_diagnostics_include_all_loop_warnings(self) -> None:
        self.runtime.ingest_telemetry(
            "pod-1", [_frame("e1", "loop-a"), _frame("e2", "loop-b")]
        )
        diag = self.runtime.get_pod_diagnostics("pod-1")
        loop_ids = {w["loop_id"] for w in diag["calibration_warnings"]}
        self.assertEqual(loop_ids, {"loop-a", "loop-b"})

    def test_pod_level_baseline_lifecycle_unchanged_by_loop_calibration(self) -> None:
        # Publishing loop calibrations must not advance the pod baseline version.
        self.runtime.ingest_telemetry("pod-1", [_frame("e1", "loop-a")])
        pod_diag = self.runtime.get_pod_diagnostics("pod-1")
        pod_version_before = pod_diag["baseline_version"]
        self.runtime.publish_loop_calibration("pod-1", "loop-a", MEANS, STDS)
        pod_diag_after = self.runtime.get_pod_diagnostics("pod-1")
        self.assertEqual(
            pod_diag_after["baseline_version"], pod_version_before
        )
        # The pod-scoped module versions remain untouched by the loop rollout.
        self.assertEqual(
            pod_diag_after["module_versions"]["cap_controller"], pod_version_before
        )


if __name__ == "__main__":
    unittest.main()
