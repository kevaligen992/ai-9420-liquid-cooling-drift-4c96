"""Unit tests for sensor_norm affine invariance, pod isolation, and zero-variance safety."""

from __future__ import annotations

import math
import unittest

from liquid_cooling_pue.dc_state_db.contracts import CoolingBaselineRecord
from liquid_cooling_pue.rack_telemetry import RawTelemetryFrame, UnitHarmonizer
from liquid_cooling_pue.sensor_norm import LoopNormBaseline, PodLoopNormalizer


class TestSensorNorm(unittest.TestCase):
    def _baseline(self, pod_id: str, loop_id: str, version: int = 1) -> CoolingBaselineRecord:
        return CoolingBaselineRecord(
            pod_id=pod_id,
            loop_id=loop_id,
            baseline_version=version,
            channel_means={
                "inlet_temp_c": 26.0,
                "outlet_temp_c": 34.5,
                "delta_t_c": 8.5,
                "coolant_flow_lpm": 62.0,
                "it_power_kw": 36.0,
                "facility_power_kw": 41.04,
                "pue": 1.14,
            },
            channel_stds={
                "inlet_temp_c": 1.2,
                "outlet_temp_c": 1.5,
                "delta_t_c": 0.9,
                "coolant_flow_lpm": 3.5,
                "it_power_kw": 4.0,
                "facility_power_kw": 4.6,
                "pue": 0.025,
            },
            operator="test",
            created_at=1.0,
        )

    def test_affine_scale_and_translation_invariance(self) -> None:
        harm = UnitHarmonizer()
        norm_a = PodLoopNormalizer()
        base = LoopNormBaseline(
            pod_id="pod-a",
            loop_id="loop-1",
            baseline_version=1,
            means={"inlet_temp_c": 26.0, "coolant_flow_lpm": 62.0, "pue": 1.14},
            stds={"inlet_temp_c": 1.2, "coolant_flow_lpm": 3.5, "pue": 0.025},
        )
        norm_a.register_loop_baseline(base)

        scale = {"inlet_temp_c": 1.8, "coolant_flow_lpm": 0.06, "pue": 100.0}
        shift = {"inlet_temp_c": 32.0, "coolant_flow_lpm": 10.0, "pue": 5.0}
        transformed_base = PodLoopNormalizer.transform_baseline_affine(base, scale, shift)
        norm_b = PodLoopNormalizer()
        norm_b.register_loop_baseline(transformed_base)

        f1 = harm.harmonize(
            RawTelemetryFrame(
                event_id="e1",
                pod_id="pod-a",
                rack_id="r1",
                loop_id="loop-1",
                ts=10.0,
                inlet_temp=28.4,
                outlet_temp=36.9,
                coolant_flow=55.0,
                it_power=36.0,
                facility_power=42.84,
            )
        )
        f2 = harm.harmonize(
            RawTelemetryFrame(
                event_id="e2",
                pod_id="pod-a",
                rack_id="r1",
                loop_id="loop-1",
                ts=10.0,
                inlet_temp=28.4 * 1.8 + 32.0,
                outlet_temp=36.9 * 1.8 + 32.0,
                coolant_flow=55.0 * 0.06 + 10.0,
                it_power=36.0,
                facility_power=42.84,
            )
        )
        res1 = norm_a.normalize(f1, update_online=False)
        res2 = norm_b.normalize(f2, update_online=False)
        self.assertAlmostEqual(
            res1.channels["inlet_temp_c"].z_score,
            res2.channels["inlet_temp_c"].z_score,
            places=9,
        )
        self.assertAlmostEqual(
            res1.channels["coolant_flow_lpm"].z_score,
            res2.channels["coolant_flow_lpm"].z_score,
            places=9,
        )

    def test_mixed_unit_frames_produce_identical_z_scores(self) -> None:
        harm = UnitHarmonizer()
        norm = PodLoopNormalizer()
        norm.sync_baseline(self._baseline("pod-u", "loop-u"))
        f_metric = harm.harmonize(
            RawTelemetryFrame(
                event_id="m1",
                pod_id="pod-u",
                rack_id="r1",
                loop_id="loop-u",
                ts=1.0,
                inlet_temp=27.2,
                outlet_temp=36.6,
                temp_unit="C",
                coolant_flow=58.5,
                flow_unit="L/min",
                it_power=38.0,
                facility_power=45.6,
                power_unit="kW",
            )
        )
        f_alt = harm.harmonize(
            RawTelemetryFrame(
                event_id="m2",
                pod_id="pod-u",
                rack_id="r1",
                loop_id="loop-u",
                ts=2.0,
                inlet_temp=27.2 + 273.15,
                outlet_temp=36.6 + 273.15,
                temp_unit="K",
                coolant_flow=58.5 * 0.06,
                flow_unit="m3/h",
                it_power=38000.0,
                facility_power=45600.0,
                power_unit="W",
            )
        )
        z1 = norm.normalize(f_metric, update_online=False).active_z_scores()
        z2 = norm.normalize(f_alt, update_online=False).active_z_scores()
        self.assertEqual(set(z1.keys()), set(z2.keys()))
        for ch in z1:
            self.assertAlmostEqual(z1[ch], z2[ch], places=9)

    def test_cross_pod_and_loop_isolation_no_leakage(self) -> None:
        harm = UnitHarmonizer()
        norm = PodLoopNormalizer()
        norm.sync_baseline(self._baseline("pod-a", "loop-a"))
        norm.sync_baseline(
            CoolingBaselineRecord(
                pod_id="pod-b",
                loop_id="loop-b",
                baseline_version=1,
                channel_means={"coolant_flow_lpm": 120.0, "delta_t_c": 14.0, "pue": 1.25},
                channel_stds={"coolant_flow_lpm": 10.0, "delta_t_c": 2.0, "pue": 0.05},
                operator="test",
                created_at=1.0,
            )
        )
        fa = harm.harmonize(
            RawTelemetryFrame(
                event_id="a1",
                pod_id="pod-a",
                rack_id="r1",
                loop_id="loop-a",
                ts=1.0,
                coolant_flow=62.0,
                inlet_temp=26.0,
                outlet_temp=34.5,
                it_power=36.0,
                facility_power=41.04,
            )
        )
        fb = harm.harmonize(
            RawTelemetryFrame(
                event_id="b1",
                pod_id="pod-b",
                rack_id="r2",
                loop_id="loop-b",
                ts=1.0,
                coolant_flow=120.0,
                inlet_temp=20.0,
                outlet_temp=34.0,
                it_power=36.0,
                facility_power=45.0,
            )
        )
        za = norm.normalize(fa).active_z_scores()
        zb = norm.normalize(fb).active_z_scores()
        self.assertAlmostEqual(za["coolant_flow_lpm"], 0.0, places=6)
        self.assertAlmostEqual(zb["coolant_flow_lpm"], 0.0, places=6)

    def test_zero_variance_baseline_avoids_zero_division(self) -> None:
        harm = UnitHarmonizer()
        norm = PodLoopNormalizer()
        norm.sync_baseline(
            CoolingBaselineRecord(
                pod_id="pod-z",
                loop_id="loop-z",
                baseline_version=1,
                channel_means={"coolant_flow_lpm": 60.0, "delta_t_c": 8.0},
                channel_stds={"coolant_flow_lpm": 0.0, "delta_t_c": 0.0},
                operator="test",
                created_at=1.0,
            )
        )
        f_flat = harm.harmonize(
            RawTelemetryFrame(
                event_id="z1",
                pod_id="pod-z",
                rack_id="r1",
                loop_id="loop-z",
                ts=1.0,
                coolant_flow=60.0,
                inlet_temp=26.0,
                outlet_temp=34.0,
            )
        )
        res_flat = norm.normalize(f_flat, update_online=False)
        self.assertTrue(res_flat.channels["coolant_flow_lpm"].is_skipped)
        self.assertEqual(res_flat.channels["coolant_flow_lpm"].skip_reason, "ZERO_VARIANCE")

        f_spike = harm.harmonize(
            RawTelemetryFrame(
                event_id="z2",
                pod_id="pod-z",
                rack_id="r1",
                loop_id="loop-z",
                ts=2.0,
                coolant_flow=60.0,
                inlet_temp=26.0,
                outlet_temp=48.0,
            )
        )
        res_spike = norm.normalize(f_spike, update_online=False)
        self.assertFalse(res_spike.channels["delta_t_c"].is_skipped)
        self.assertTrue(math.isfinite(res_spike.channels["delta_t_c"].z_score))
        self.assertGreater(res_spike.channels["delta_t_c"].z_score, 5.0)

    def test_dead_probe_excluded_from_active_z_scores(self) -> None:
        harm = UnitHarmonizer()
        norm = PodLoopNormalizer()
        norm.sync_baseline(self._baseline("pod-d", "loop-d"))
        frame = harm.harmonize(
            RawTelemetryFrame(
                event_id="d1",
                pod_id="pod-d",
                rack_id="r1",
                loop_id="loop-d",
                ts=1.0,
                inlet_temp=26.0,
                outlet_temp=46.0,
                coolant_flow=60.0,
                it_power=36.0,
                facility_power=49.0,
            )
        )
        res = norm.normalize(frame, excluded_channels=["coolant_flow_lpm"])
        self.assertNotIn("coolant_flow_lpm", res.active_channels)
        self.assertIn("coolant_flow_lpm", res.skipped_channels)
        self.assertEqual(res.channels["coolant_flow_lpm"].skip_reason, "DEAD_PROBE")
        self.assertGreater(res.channels["delta_t_c"].z_score, 10.0)

    def test_zero_load_and_missing_channels_skipped_cleanly(self) -> None:
        harm = UnitHarmonizer()
        norm = PodLoopNormalizer()
        norm.sync_baseline(self._baseline("pod-m", "loop-m"))
        frame = harm.harmonize(
            RawTelemetryFrame(
                event_id="m1",
                pod_id="pod-m",
                rack_id="r1",
                loop_id="loop-m",
                ts=1.0,
                inlet_temp=None,
                outlet_temp=30.0,
                coolant_flow=61.0,
                it_power=0.0,
                facility_power=1.5,
            )
        )
        res = norm.normalize(frame)
        self.assertEqual(res.channels["inlet_temp_c"].skip_reason, "MISSING")
        self.assertEqual(res.channels["it_power_kw"].skip_reason, "ZERO_LOAD")
        self.assertEqual(res.channels["pue"].skip_reason, "ZERO_LOAD")

    def test_baseline_version_sync_resets_stale_online_stats(self) -> None:
        norm = PodLoopNormalizer()
        norm.sync_baseline(self._baseline("pod-v", "loop-v", version=1))
        self.assertEqual(norm.active_version("pod-v"), 1)
        norm.sync_baseline(self._baseline("pod-v", "loop-v", version=2))
        self.assertEqual(norm.active_version("pod-v"), 2)


if __name__ == "__main__":
    unittest.main()
