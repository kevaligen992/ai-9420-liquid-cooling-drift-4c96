"""Unit tests for dc_state_db SQLite WAL persistence, optimistic locking, and rollbacks."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from liquid_cooling_pue.dc_state_db import (
    BenchmarkHarness,
    CoolingStateStore,
    FuzzWorkloadGenerator,
    StateDbError,
    StateDbErrorCode,
    ThrottleLedgerRecord,
)


class TestDcStateDb(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="dc_state_test_")
        self.store = CoolingStateStore(Path(self._tmp.name) / "state.db")

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def test_sqlite_wal_mode_enabled_and_persists_baselines(self) -> None:
        self.assertEqual(self.store.journal_mode(), "wal")
        rec, inv = self.store.publish_baseline(
            pod_id="pod-1",
            loop_id="loop-a",
            channel_means={"pue": 1.14, "delta_t_c": 8.5},
            channel_stds={"pue": 0.025, "delta_t_c": 0.9},
            operator="ops",
        )
        self.assertEqual(rec.baseline_version, 1)
        self.assertEqual(inv, 0)
        loaded = self.store.get_active_baseline("pod-1")
        assert loaded is not None
        self.assertEqual(loaded.baseline_version, 1)
        self.assertAlmostEqual(loaded.channel_means["pue"], 1.14)

    def test_optimistic_lock_rejects_stale_expected_version(self) -> None:
        self.store.publish_baseline(
            pod_id="pod-1",
            loop_id="loop-a",
            channel_means={"pue": 1.14},
            channel_stds={"pue": 0.02},
        )
        self.store.publish_baseline(
            pod_id="pod-1",
            loop_id="loop-a",
            channel_means={"pue": 1.16},
            channel_stds={"pue": 0.02},
            expected_version=1,
        )
        with self.assertRaises(StateDbError) as ctx:
            self.store.publish_baseline(
                pod_id="pod-1",
                loop_id="loop-a",
                channel_means={"pue": 1.18},
                channel_stds={"pue": 0.02},
                expected_version=1,
            )
        self.assertEqual(ctx.exception.code, StateDbErrorCode.ERR_STALE_VERSION)

    def test_idempotent_throttle_ledger_ignores_duplicate_key(self) -> None:
        self.store.publish_baseline(
            pod_id="pod-1",
            loop_id="loop-a",
            channel_means={"pue": 1.14},
            channel_stds={"pue": 0.02},
        )
        entry = ThrottleLedgerRecord(
            idempotency_key="idem-key-001",
            pod_id="pod-1",
            rack_id="rack-1",
            baseline_version=1,
            action="THROTTLE_RACK",
            power_cap_kw=32.76,
            anomaly_score=0.86,
            drift_score=0.21,
            status="ACTIVE",
            reason="high_pue",
            created_at=100.0,
        )
        rec1, inserted1 = self.store.record_throttle_decision(entry)
        rec2, inserted2 = self.store.record_throttle_decision(entry)
        self.assertTrue(inserted1)
        self.assertFalse(inserted2)
        self.assertEqual(rec1.idempotency_key, rec2.idempotency_key)
        self.assertEqual(len(self.store.list_throttle_ledger("pod-1")), 1)

    def test_stale_throttle_decision_rejected_by_store(self) -> None:
        self.store.publish_baseline("pod-1", "loop-a", {"pue": 1.14}, {"pue": 0.02})
        self.store.publish_baseline("pod-1", "loop-a", {"pue": 1.16}, {"pue": 0.02}, expected_version=1)
        stale_entry = ThrottleLedgerRecord(
            idempotency_key="stale-key-1",
            pod_id="pod-1",
            rack_id="rack-1",
            baseline_version=1,
            action="THROTTLE_RACK",
            power_cap_kw=32.0,
            anomaly_score=0.85,
            drift_score=0.20,
            status="ACTIVE",
            reason="stale",
            created_at=100.0,
        )
        with self.assertRaises(StateDbError) as ctx:
            self.store.record_throttle_decision(stale_entry)
        self.assertEqual(ctx.exception.code, StateDbErrorCode.ERR_STALE_VERSION)

    def test_baseline_rollback_invalidates_stale_decisions_and_audits(self) -> None:
        self.store.publish_baseline("pod-1", "loop-a", {"pue": 1.14}, {"pue": 0.02})
        self.store.publish_baseline("pod-1", "loop-a", {"pue": 1.22}, {"pue": 0.03}, expected_version=1)
        self.store.record_throttle_decision(
            ThrottleLedgerRecord(
                idempotency_key="v2-dec-1",
                pod_id="pod-1",
                rack_id="rack-1",
                baseline_version=2,
                action="THROTTLE_RACK",
                power_cap_kw=32.76,
                anomaly_score=0.84,
                drift_score=0.25,
                status="ACTIVE",
                reason="v2_anomaly",
                created_at=200.0,
            )
        )
        new_base, audit = self.store.rollback_baseline(
            pod_id="pod-1",
            target_version=1,
            expected_version=2,
            operator="lead-sre",
            reason="bad_calibration",
        )
        self.assertEqual(new_base.baseline_version, 3)
        self.assertEqual(new_base.source_action, "ROLLBACK")
        self.assertAlmostEqual(new_base.channel_means["pue"], 1.14)
        self.assertEqual(audit.invalidated_decisions, 1)
        self.assertEqual(len(self.store.list_throttle_ledger("pod-1", active_only=True)), 0)
        self.assertEqual(len(self.store.list_rollback_audits("pod-1")), 1)

    def test_probe_replacement_bumps_version_and_clears_quarantine(self) -> None:
        self.store.publish_baseline("pod-1", "loop-a", {"pue": 1.14}, {"pue": 0.02})
        self.store.upsert_quarantine(
            pod_id="pod-1",
            rack_id="rack-2",
            channel="coolant_flow_lpm",
            baseline_version=1,
            reason="flatline",
            stuck_value=60.0,
        )
        self.assertEqual(len(self.store.list_quarantines("pod-1", active_only=True)), 1)
        new_base, _ = self.store.replace_probe_and_bump_version(
            pod_id="pod-1",
            rack_id="rack-2",
            channel="coolant_flow_lpm",
            operator="field-tech",
            expected_version=1,
        )
        self.assertEqual(new_base.baseline_version, 2)
        self.assertEqual(len(self.store.list_quarantines("pod-1", active_only=True)), 0)
        all_q = self.store.list_quarantines("pod-1", active_only=False)
        self.assertEqual(all_q[0].status, "CLEARED")

    def test_benchmark_harness_and_fuzz_generator_metrics(self) -> None:
        harness = BenchmarkHarness()
        metrics = harness.run(range(200), lambda x: x * x)
        self.assertEqual(metrics.items_processed, 200)
        self.assertGreater(metrics.throughput_per_sec, 0.0)
        self.assertGreaterEqual(metrics.peak_memory_bytes, 0)

        suite = FuzzWorkloadGenerator(seed=7).generate_suite()
        self.assertEqual(len(suite), 5)
        self.assertTrue(all(len(s.frames) >= 10 for s in suite))


if __name__ == "__main__":
    unittest.main()
