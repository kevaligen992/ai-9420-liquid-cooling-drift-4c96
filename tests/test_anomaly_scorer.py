"""Unit tests for anomaly_scorer extreme stability and ambient shift discrimination."""

from __future__ import annotations

import math
import unittest

from liquid_cooling_pue.anomaly_scorer import (
    AnomalyCategory,
    StableAnomalyScorer,
    stable_log_sum_exp,
    stable_sigmoid,
    stable_softmax,
)
from liquid_cooling_pue.dead_probe_guard.contracts import DeadProbeAssessment
from liquid_cooling_pue.sensor_norm.contracts import NormalizedChannel, NormalizedFrame


class TestAnomalyScorer(unittest.TestCase):
    def _make_norm(
        self,
        z_map: dict[str, tuple[float, float]],
        skipped: dict[str, str] | None = None,
    ) -> NormalizedFrame:
        channels: dict[str, NormalizedChannel] = {}
        active: list[str] = []
        skipped_list: list[str] = []
        for ch, (raw, z) in z_map.items():
            channels[ch] = NormalizedChannel(
                channel=ch,
                raw_value=raw,
                z_score=z,
                is_skipped=False,
            )
            active.append(ch)
        for ch, reason in (skipped or {}).items():
            channels[ch] = NormalizedChannel(
                channel=ch,
                raw_value=None,
                z_score=0.0,
                is_skipped=True,
                skip_reason=reason,
            )
            skipped_list.append(ch)
        return NormalizedFrame(
            event_id="evt-1",
            pod_id="pod-1",
            rack_id="rack-1",
            loop_id="loop-1",
            ts=10.0,
            baseline_version=1,
            channels=channels,
            active_channels=active,
            skipped_channels=skipped_list,
        )

    def test_extreme_positive_and_negative_logits_no_overflow(self) -> None:
        for val in (-1e12, -1e6, -1000.0, 0.0, 1000.0, 1e6, 1e12, math.inf, -math.inf):
            p = stable_sigmoid(val)
            self.assertTrue(math.isfinite(p))
            self.assertGreaterEqual(p, 0.0)
            self.assertLessEqual(p, 1.0)
        self.assertGreater(stable_sigmoid(1e6), 0.99999)
        self.assertLess(stable_sigmoid(-1e6), 1e-5)

    def test_log_sum_exp_and_softmax_extreme_values_finite(self) -> None:
        lse = stable_log_sum_exp([1e6, 1e6 - 1.0, -1e6])
        self.assertTrue(math.isfinite(lse))
        self.assertGreater(lse, 1e6)

        probs = stable_softmax([1e6, 1e6 - 2.0, -1e6])
        self.assertTrue(all(math.isfinite(p) and 0.0 <= p <= 1.0 for p in probs))
        self.assertAlmostEqual(sum(probs), 1.0, places=9)

    def test_ambient_inlet_shift_separated_from_pue_degradation(self) -> None:
        scorer = StableAnomalyScorer()
        norm = self._make_norm(
            {
                "inlet_temp_c": (31.0, 4.1),
                "outlet_temp_c": (39.6, 3.4),
                "delta_t_c": (8.6, 0.11),
                "coolant_flow_lpm": (62.5, 0.14),
                "pue": (1.145, 0.2),
            }
        )
        dead = DeadProbeAssessment(
            event_id="evt-1",
            pod_id="pod-1",
            rack_id="rack-1",
            loop_id="loop-1",
            baseline_version=1,
            healthy_channels=list(norm.active_channels),
        )
        res = scorer.score(norm, dead)
        self.assertTrue(res.ambient_shift_detected)
        self.assertEqual(res.category, AnomalyCategory.AMBIENT_SHIFT)
        self.assertLess(res.anomaly_probability, 0.35)

    def test_genuine_pue_degradation_scores_high(self) -> None:
        scorer = StableAnomalyScorer()
        norm = self._make_norm(
            {
                "inlet_temp_c": (26.2, 0.16),
                "outlet_temp_c": (41.0, 4.3),
                "delta_t_c": (14.8, 3.8),
                "coolant_flow_lpm": (48.0, -4.0),
                "pue": (1.28, 5.6),
            }
        )
        dead = DeadProbeAssessment(
            event_id="evt-1",
            pod_id="pod-1",
            rack_id="rack-1",
            loop_id="loop-1",
            baseline_version=1,
            healthy_channels=list(norm.active_channels),
        )
        res = scorer.score(norm, dead)
        self.assertFalse(res.ambient_shift_detected)
        self.assertGreater(res.anomaly_probability, 0.85)
        self.assertIn(res.category, (AnomalyCategory.PUE_DEGRADATION, AnomalyCategory.THERMAL_RUNAWAY))

    def test_thermal_runaway_detected_even_with_dead_flow_probe(self) -> None:
        scorer = StableAnomalyScorer()
        norm = self._make_norm(
            {
                "inlet_temp_c": (26.0, 0.0),
                "outlet_temp_c": (50.5, 10.6),
                "delta_t_c": (24.5, 17.7),
                "pue": (1.39, 10.0),
            },
            skipped={"coolant_flow_lpm": "DEAD_PROBE"},
        )
        dead = DeadProbeAssessment(
            event_id="evt-1",
            pod_id="pod-1",
            rack_id="rack-1",
            loop_id="loop-1",
            baseline_version=1,
            dead_channels=["coolant_flow_lpm"],
            healthy_channels=["inlet_temp_c", "outlet_temp_c", "delta_t_c", "pue"],
        )
        res = scorer.score(norm, dead)
        self.assertTrue(res.thermal_runaway_detected)
        self.assertEqual(res.category, AnomalyCategory.THERMAL_RUNAWAY)
        self.assertGreater(res.anomaly_probability, 0.94)
        self.assertNotIn("coolant_flow_lpm", res.used_channels)

    def test_extreme_z_score_million_bounded_without_nan(self) -> None:
        scorer = StableAnomalyScorer()
        norm = self._make_norm(
            {
                "delta_t_c": (1e6, 1e6),
                "pue": (1e6, 1e6),
                "coolant_flow_lpm": (-1e6, -1e6),
            }
        )
        dead = DeadProbeAssessment(
            event_id="evt-ext",
            pod_id="pod-1",
            rack_id="rack-1",
            loop_id="loop-1",
            baseline_version=1,
            healthy_channels=["delta_t_c", "pue", "coolant_flow_lpm"],
        )
        res = scorer.score(norm, dead)
        self.assertTrue(math.isfinite(res.anomaly_probability))
        self.assertTrue(math.isfinite(res.ood_distance))
        self.assertGreaterEqual(res.anomaly_probability, 0.99)
        self.assertLessEqual(res.anomaly_probability, 1.0)

    def test_all_channels_skipped_safe_fallback_score(self) -> None:
        scorer = StableAnomalyScorer()
        norm = self._make_norm({}, skipped={"pue": "DEAD_PROBE", "delta_t_c": "MISSING"})
        dead = DeadProbeAssessment(
            event_id="evt-empty",
            pod_id="pod-1",
            rack_id="rack-1",
            loop_id="loop-1",
            baseline_version=1,
            dead_channels=["pue"],
            healthy_channels=[],
            quorum_met=False,
        )
        res = scorer.score(norm, dead)
        self.assertEqual(res.category, AnomalyCategory.SENSOR_DEGRADED)
        self.assertTrue(math.isfinite(res.anomaly_probability))


if __name__ == "__main__":
    unittest.main()
