"""Unit tests for rack_telemetry harmonization, tri-state missingness, and bounded buffering."""

from __future__ import annotations

import math
import unittest

from liquid_cooling_pue.rack_telemetry import (
    BoundedTelemetryIngestor,
    ChannelQuality,
    IngestConfig,
    RawTelemetryFrame,
    TelemetryError,
    TelemetryErrorCode,
    UnitHarmonizer,
)


class TestRackTelemetry(unittest.TestCase):
    def test_unit_harmonization_kelvin_m3h_watts(self) -> None:
        harm = UnitHarmonizer()
        raw = RawTelemetryFrame(
            event_id="e1",
            pod_id="pod-a",
            rack_id="r1",
            loop_id="loop-1",
            ts=100.0,
            inlet_temp=299.15,
            outlet_temp=307.65,
            temp_unit="K",
            coolant_flow=3.6,
            flow_unit="m3/h",
            it_power=36000.0,
            facility_power=41040.0,
            power_unit="W",
            cumulative_energy_kwh=1e12 + 5.0,
        )
        canon = harm.harmonize(raw)
        self.assertAlmostEqual(canon.channels["inlet_temp_c"].value or 0.0, 26.0, places=6)
        self.assertAlmostEqual(canon.channels["outlet_temp_c"].value or 0.0, 34.5, places=6)
        self.assertAlmostEqual(canon.channels["delta_t_c"].value or 0.0, 8.5, places=6)
        self.assertAlmostEqual(canon.channels["coolant_flow_lpm"].value or 0.0, 60.0, places=6)
        self.assertAlmostEqual(canon.channels["it_power_kw"].value or 0.0, 36.0, places=6)
        self.assertAlmostEqual(canon.channels["facility_power_kw"].value or 0.0, 41.04, places=6)
        self.assertAlmostEqual(canon.channels["pue"].value or 0.0, 1.14, places=6)

    def test_tristate_missing_zero_load_and_probe_stuck(self) -> None:
        harm = UnitHarmonizer()
        raw = RawTelemetryFrame(
            event_id="e2",
            pod_id="pod-a",
            rack_id="r1",
            loop_id="loop-1",
            ts=101.0,
            inlet_temp=None,
            outlet_temp=31.0,
            coolant_flow=55.0,
            it_power=0.0,
            facility_power=2.2,
            probe_flags={"coolant_flow_lpm": "STUCK"},
        )
        canon = harm.harmonize(raw)
        self.assertEqual(canon.channels["inlet_temp_c"].quality, ChannelQuality.MISSING)
        self.assertEqual(canon.channels["delta_t_c"].quality, ChannelQuality.MISSING)
        self.assertEqual(canon.channels["it_power_kw"].quality, ChannelQuality.ZERO_LOAD)
        self.assertEqual(canon.channels["pue"].quality, ChannelQuality.ZERO_LOAD)
        self.assertIsNone(canon.channels["pue"].value)
        self.assertEqual(canon.channels["coolant_flow_lpm"].quality, ChannelQuality.PROBE_STUCK)
        self.assertIn("coolant_flow_lpm", canon.stuck_channels())

    def test_out_of_order_reordering_and_bounded_buffer(self) -> None:
        ingestor = BoundedTelemetryIngestor(
            config=IngestConfig(reorder_window_size=3, max_lateness_sec=60.0, dedup_cache_size=32)
        )
        frames = [
            {"event_id": "e4", "pod_id": "p1", "rack_id": "r1", "ts": 104.0, "it_power": 10.0, "facility_power": 11.4},
            {"event_id": "e2", "pod_id": "p1", "rack_id": "r1", "ts": 102.0, "it_power": 10.0, "facility_power": 11.4},
            {"event_id": "e5", "pod_id": "p1", "rack_id": "r1", "ts": 105.0, "it_power": 10.0, "facility_power": 11.4},
            {"event_id": "e1", "pod_id": "p1", "rack_id": "r1", "ts": 101.0, "it_power": 10.0, "facility_power": 11.4},
            {"event_id": "e3", "pod_id": "p1", "rack_id": "r1", "ts": 103.0, "it_power": 10.0, "facility_power": 11.4},
        ]
        res = ingestor.ingest_batch(frames, flush=False)
        self.assertLessEqual(ingestor.buffered_size("p1"), 3)
        drained = res.accepted + ingestor.flush_pod("p1")
        timestamps = [f.ts for f in drained]
        self.assertEqual(timestamps, sorted(timestamps))
        self.assertEqual(len(drained), 5)

    def test_late_frame_dropped_beyond_watermark(self) -> None:
        ingestor = BoundedTelemetryIngestor(
            config=IngestConfig(reorder_window_size=4, max_lateness_sec=10.0, dedup_cache_size=32)
        )
        res = ingestor.ingest_batch(
            [
                {"event_id": "fresh", "pod_id": "p1", "rack_id": "r1", "ts": 200.0},
                {"event_id": "too-old", "pod_id": "p1", "rack_id": "r1", "ts": 150.0},
            ],
            flush=True,
        )
        self.assertEqual([f.event_id for f in res.accepted], ["fresh"])
        self.assertEqual(res.dropped_late, ["too-old"])

    def test_duplicate_event_id_deduplication_bounded_cache(self) -> None:
        ingestor = BoundedTelemetryIngestor(
            config=IngestConfig(reorder_window_size=8, max_lateness_sec=60.0, dedup_cache_size=4)
        )
        res = ingestor.ingest_batch(
            [
                {"event_id": "dup-1", "pod_id": "p1", "rack_id": "r1", "ts": 10.0},
                {"event_id": "dup-1", "pod_id": "p1", "rack_id": "r1", "ts": 10.0},
                {"event_id": "id-2", "pod_id": "p1", "rack_id": "r1", "ts": 11.0},
                {"event_id": "id-3", "pod_id": "p1", "rack_id": "r1", "ts": 12.0},
                {"event_id": "id-4", "pod_id": "p1", "rack_id": "r1", "ts": 13.0},
                {"event_id": "id-5", "pod_id": "p1", "rack_id": "r1", "ts": 14.0},
            ],
            flush=True,
        )
        self.assertEqual(res.duplicates, ["dup-1"])
        self.assertEqual(len(res.accepted), 5)
        self.assertLessEqual(ingestor.dedup_cache_size(), 4)

    def test_invalid_unit_raises_typed_error(self) -> None:
        harm = UnitHarmonizer()
        raw = RawTelemetryFrame(
            event_id="bad-u",
            pod_id="p1",
            rack_id="r1",
            loop_id="l1",
            ts=100.0,
            coolant_flow=12.0,
            flow_unit="gal/min",
        )
        with self.assertRaises(TelemetryError) as ctx:
            harm.harmonize(raw)
        self.assertEqual(ctx.exception.code, TelemetryErrorCode.ERR_INVALID_UNIT)

    def test_non_finite_values_classified_as_missing(self) -> None:
        harm = UnitHarmonizer()
        raw = RawTelemetryFrame(
            event_id="nan-1",
            pod_id="p1",
            rack_id="r1",
            loop_id="l1",
            ts=100.0,
            inlet_temp=math.nan,
            outlet_temp=math.inf,
            coolant_flow=60.0,
            cumulative_energy_kwh=math.nan,
        )
        canon = harm.harmonize(raw)
        self.assertEqual(canon.channels["inlet_temp_c"].quality, ChannelQuality.MISSING)
        self.assertEqual(canon.channels["outlet_temp_c"].quality, ChannelQuality.MISSING)
        self.assertEqual(canon.energy_quality, ChannelQuality.MISSING)


if __name__ == "__main__":
    unittest.main()
