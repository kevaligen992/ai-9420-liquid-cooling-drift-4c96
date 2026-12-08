"""Unit tests for delta_moments huge-offset stability and parallel merge invariance."""

from __future__ import annotations

import math
import random
import statistics
import unittest

from liquid_cooling_pue.delta_moments import (
    MomentsError,
    MomentsErrorCode,
    MultivariateMomentEngine,
    ShiftedCovarianceAccumulator,
    ShiftedScalarAccumulator,
)


class TestDeltaMoments(unittest.TestCase):
    def test_huge_cumulative_offset_no_catastrophic_cancellation(self) -> None:
        base = 1_000_000_000.0
        deltas = [0.1, 0.4, 0.9, 1.2, 1.6, 2.0, 2.5, 3.1]
        expected_var = statistics.variance(deltas)
        acc = ShiftedScalarAccumulator()
        acc.update_many(base + d for d in deltas)
        snap = acc.snapshot()
        self.assertTrue(math.isfinite(snap.sample_variance))
        self.assertGreater(snap.sample_variance, 0.0)
        self.assertAlmostEqual(snap.sample_variance, expected_var, places=6)

        # Even at 1e12 offset, variance remains accurate and strictly positive.
        huge_base = 1_000_000_000_000.0
        huge_deltas = [1.0, 2.0, 3.0, 4.0, 5.0]
        acc_huge = ShiftedScalarAccumulator()
        acc_huge.update_many(huge_base + d for d in huge_deltas)
        snap_huge = acc_huge.snapshot()
        self.assertAlmostEqual(snap_huge.sample_variance, 2.5, places=6)

    def test_order_permutation_invariance_mean_variance_covariance(self) -> None:
        rng = random.Random(101)
        pairs = [(8.0 + i * 0.15, 1.12 + i * 0.008) for i in range(40)]
        acc_fwd = ShiftedCovarianceAccumulator("delta_t_c", "pue")
        for x, y in pairs:
            acc_fwd.update(x, y)

        shuffled = list(pairs)
        rng.shuffle(shuffled)
        acc_shuf = ShiftedCovarianceAccumulator("delta_t_c", "pue")
        for x, y in shuffled:
            acc_shuf.update(x, y)

        s_fwd = acc_fwd.snapshot()
        s_shuf = acc_shuf.snapshot()
        self.assertAlmostEqual(s_fwd.covariance, s_shuf.covariance, places=9)
        self.assertAlmostEqual(s_fwd.correlation, s_shuf.correlation, places=9)

    def test_parallel_chunk_merge_matches_single_pass(self) -> None:
        base = 1e9
        values = [base + (i * 0.37) % 5.3 for i in range(90)]
        single = ShiftedScalarAccumulator()
        single.update_many(values)

        chunk_a = ShiftedScalarAccumulator()
        chunk_b = ShiftedScalarAccumulator()
        chunk_c = ShiftedScalarAccumulator()
        chunk_a.update_many(values[:23])
        chunk_b.update_many(values[23:61])
        chunk_c.update_many(values[61:])
        merged = chunk_c.merge(chunk_a).merge(chunk_b)

        s1 = single.snapshot()
        s2 = merged.snapshot()
        self.assertEqual(s1.count, s2.count)
        self.assertAlmostEqual(s1.mean, s2.mean, places=7)
        self.assertAlmostEqual(s1.sample_variance, s2.sample_variance, places=7)
        self.assertAlmostEqual(s1.std, s2.std, places=7)

    def test_zero_variance_stuck_channel_safe_correlation(self) -> None:
        cov = ShiftedCovarianceAccumulator("coolant_flow_lpm", "pue")
        for i in range(15):
            cov.update(60.0, 1.14 + i * 0.01)
        snap = cov.snapshot()
        self.assertEqual(snap.correlation, 0.0)
        self.assertTrue(math.isfinite(snap.covariance))

        scalar = ShiftedScalarAccumulator()
        scalar.update_many([60.0] * 12)
        sc_snap = scalar.snapshot()
        self.assertTrue(sc_snap.is_zero_variance)
        self.assertEqual(sc_snap.std, 0.0)

    def test_non_finite_input_raises_moments_error(self) -> None:
        acc = ShiftedScalarAccumulator()
        with self.assertRaises(MomentsError) as ctx:
            acc.update(math.nan)
        self.assertEqual(ctx.exception.code, MomentsErrorCode.ERR_NON_FINITE)

    def test_multivariate_engine_energy_counter_and_merge(self) -> None:
        e1 = MultivariateMomentEngine("pod-1")
        e2 = MultivariateMomentEngine("pod-1")
        e_full = MultivariateMomentEngine("pod-1")
        rows = [
            ({"delta_t_c": 8.0 + i * 0.2, "pue": 1.13 + i * 0.005, "coolant_flow_lpm": 62.0 - i * 0.3}, 1e12 + i * 1.5)
            for i in range(20)
        ]
        for idx, (vals, kwh) in enumerate(rows):
            e_full.update(vals, cumulative_energy_kwh=kwh)
            if idx < 9:
                e1.update(vals, cumulative_energy_kwh=kwh)
            else:
                e2.update(vals, cumulative_energy_kwh=kwh)

        merged = e1.merge(e2).snapshot()
        full = e_full.snapshot()
        self.assertAlmostEqual(
            merged.channels["pue"].sample_variance,
            full.channels["pue"].sample_variance,
            places=10,
        )
        self.assertAlmostEqual(
            merged.covariances["delta_t_c:pue"].covariance,
            full.covariances["delta_t_c:pue"].covariance,
            places=10,
        )
        assert merged.energy_counter is not None and full.energy_counter is not None
        self.assertAlmostEqual(
            merged.energy_counter.sample_variance,
            full.energy_counter.sample_variance,
            places=6,
        )

    def test_pod_mismatch_merge_rejected(self) -> None:
        e1 = MultivariateMomentEngine("pod-a")
        e2 = MultivariateMomentEngine("pod-b")
        with self.assertRaises(MomentsError) as ctx:
            e1.merge(e2)
        self.assertEqual(ctx.exception.code, MomentsErrorCode.ERR_POD_MISMATCH)


if __name__ == "__main__":
    unittest.main()
