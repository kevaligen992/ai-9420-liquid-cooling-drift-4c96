"""Unit tests for loop-scoped calibration baseline persistence and rollback."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from liquid_cooling_pue.dc_state_db import (
    CoolingStateStore,
    StateDbError,
    StateDbErrorCode,
)

MEANS = {"pue": 1.14, "delta_t_c": 8.5, "outlet_temp_c": 34.5}
STDS = {"pue": 0.025, "delta_t_c": 0.9, "outlet_temp_c": 1.5}


class TestLoopCalibrationStore(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="loop_cal_test_")
        self.store = CoolingStateStore(Path(self._tmp.name) / "state.db")

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def test_loop_versions_are_independent_per_loop(self) -> None:
        a1 = self.store.publish_loop_baseline("pod-1", "loop-a", MEANS, STDS)
        b1 = self.store.publish_loop_baseline("pod-1", "loop-b", MEANS, STDS)
        self.assertEqual(a1.baseline_version, 1)
        self.assertEqual(b1.baseline_version, 1)
        a2 = self.store.publish_loop_baseline(
            "pod-1", "loop-a", {**MEANS, "pue": 1.20}, STDS, expected_version=1
        )
        self.assertEqual(a2.baseline_version, 2)
        # loop-b remains at v1 despite loop-a advancing.
        active_b = self.store.get_active_loop_baseline("pod-1", "loop-b")
        assert active_b is not None
        self.assertEqual(active_b.baseline_version, 1)
        active_a = self.store.get_active_loop_baseline("pod-1", "loop-a")
        assert active_a is not None
        self.assertEqual(active_a.channel_means["pue"], 1.20)

    def test_concurrent_loop_publishes_do_not_clash(self) -> None:
        # Both loops publish v1 then v2 interleaved; version sequences stay isolated.
        self.store.publish_loop_baseline("pod-1", "loop-a", MEANS, STDS)
        self.store.publish_loop_baseline("pod-1", "loop-b", MEANS, STDS)
        self.store.publish_loop_baseline(
            "pod-1", "loop-a", {**MEANS, "pue": 1.18}, STDS, expected_version=1
        )
        self.store.publish_loop_baseline(
            "pod-1", "loop-b", {**MEANS, "pue": 1.22}, STDS, expected_version=1
        )
        rows = self.store.list_loop_baselines("pod-1")
        self.assertEqual([(r.loop_id, r.baseline_version) for r in rows], [
            ("loop-a", 1), ("loop-a", 2), ("loop-b", 1), ("loop-b", 2),
        ])

    def test_optimistic_lock_conflict_is_loop_scoped(self) -> None:
        self.store.publish_loop_baseline("pod-1", "loop-a", MEANS, STDS)
        self.store.publish_loop_baseline("pod-1", "loop-a", MEANS, STDS, expected_version=1)
        with self.assertRaises(StateDbError) as ctx:
            self.store.publish_loop_baseline(
                "pod-1", "loop-a", MEANS, STDS, expected_version=1
            )
        self.assertEqual(ctx.exception.code, StateDbErrorCode.ERR_STALE_VERSION)
        # A stale expected version on one loop does not poison the sibling loop.
        ok = self.store.publish_loop_baseline("pod-1", "loop-b", MEANS, STDS)
        self.assertEqual(ok.baseline_version, 1)

    def test_loop_baseline_does_not_touch_pod_throttle_ledger(self) -> None:
        # Pod-level baseline and an active throttle entry exist.
        self.store.publish_baseline("pod-1", "loop-a", MEANS, STDS)
        from liquid_cooling_pue.dc_state_db import ThrottleLedgerRecord

        self.store.record_throttle_decision(
            ThrottleLedgerRecord(
                idempotency_key="pod-ledger-1",
                pod_id="pod-1",
                rack_id="rack-1",
                baseline_version=1,
                action="THROTTLE_RACK",
                power_cap_kw=32.0,
                anomaly_score=0.85,
                drift_score=0.2,
                status="ACTIVE",
                reason="pod-level",
                created_at=10.0,
            )
        )
        # A loop calibration rollout must not invalidate the pod-scoped ledger.
        self.store.publish_loop_baseline("pod-1", "loop-a", MEANS, STDS)
        self.assertEqual(
            len(self.store.list_throttle_ledger("pod-1", active_only=True)), 1
        )

    def test_rollback_restores_prior_loop_reference_as_new_monotonic_version(self) -> None:
        self.store.publish_loop_baseline("pod-1", "loop-a", MEANS, STDS)
        self.store.publish_loop_baseline(
            "pod-1", "loop-a", {**MEANS, "pue": 1.30}, STDS, expected_version=1
        )
        record, audit = self.store.rollback_loop_baseline(
            pod_id="pod-1",
            loop_id="loop-a",
            target_version=1,
            expected_version=2,
            operator="lead-sre",
            reason="bad_calibration",
        )
        self.assertEqual(record.baseline_version, 3)
        self.assertEqual(record.source_action, "ROLLBACK")
        self.assertEqual(record.parent_version, 1)
        self.assertAlmostEqual(record.channel_means["pue"], 1.14)
        self.assertEqual(audit.to_version, 1)
        self.assertEqual(audit.new_version, 3)
        active = self.store.get_active_loop_baseline("pod-1", "loop-a")
        assert active is not None
        self.assertEqual(active.baseline_version, 3)

    def test_rollback_rejects_unknown_or_non_prior_target(self) -> None:
        self.store.publish_loop_baseline("pod-1", "loop-a", MEANS, STDS)
        with self.assertRaises(StateDbError) as ctx:
            self.store.rollback_loop_baseline("pod-1", "loop-a", 1, expected_version=1)
        self.assertEqual(ctx.exception.code, StateDbErrorCode.ERR_ROLLBACK_TARGET_INVALID)
        with self.assertRaises(StateDbError):
            self.store.rollback_loop_baseline("pod-1", "loop-a", 99, expected_version=1)

    def test_get_specific_historical_loop_version(self) -> None:
        self.store.publish_loop_baseline("pod-1", "loop-a", MEANS, STDS)
        self.store.publish_loop_baseline(
            "pod-1", "loop-a", {**MEANS, "pue": 1.25}, STDS, expected_version=1
        )
        v1 = self.store.get_loop_baseline_version("pod-1", "loop-a", 1)
        assert v1 is not None
        self.assertAlmostEqual(v1.channel_means["pue"], 1.14)
        missing = self.store.get_loop_baseline_version("pod-1", "loop-a", 99)
        self.assertIsNone(missing)


if __name__ == "__main__":
    unittest.main()
