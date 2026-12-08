"""Overflow/underflow-safe anomaly probability and OOD scoring service."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

from liquid_cooling_pue.dead_probe_guard.contracts import DeadProbeAssessment
from liquid_cooling_pue.delta_moments.contracts import VectorMomentSnapshot
from liquid_cooling_pue.sensor_norm.contracts import NormalizedFrame

from .contracts import (
    AnomalyAssessment,
    AnomalyCategory,
    AnomalyScorerConfig,
    ScorerError,
    ScorerErrorCode,
)

DEFAULT_CHANNEL_WEIGHTS: dict[str, float] = {
    "pue": 1.6,
    "delta_t_c": 1.5,
    "outlet_temp_c": 1.35,
    "coolant_flow_lpm": 1.25,
    "inlet_temp_c": 0.75,
    "facility_power_kw": 0.9,
    "it_power_kw": 0.65,
}


def stable_sigmoid(logit: float, clip: float = 40.0) -> float:
    """Numerically stable logistic function immune to extreme positive/negative overflow."""
    if math.isnan(logit):
        return 0.5
    if logit >= clip or math.isinf(logit) and logit > 0:
        return 1.0 / (1.0 + math.exp(-clip))
    if logit <= -clip or math.isinf(logit) and logit < 0:
        exp_val = math.exp(-clip)
        return exp_val / (1.0 + exp_val)
    if logit >= 0.0:
        return 1.0 / (1.0 + math.exp(-logit))
    exp_val = math.exp(logit)
    return exp_val / (1.0 + exp_val)


def stable_log_sum_exp(values: Sequence[float]) -> float:
    """Shift-stabilized log-sum-exp preventing overflow and underflow."""
    if not values:
        raise ScorerError(
            ScorerErrorCode.ERR_EMPTY_LOGITS,
            "cannot compute log-sum-exp on empty sequence",
        )
    finite = [float(v) for v in values if math.isfinite(v)]
    if not finite:
        if any(math.isinf(v) and v > 0 for v in values):
            return 1e6
        return -1e6
    max_val = max(finite)
    total = sum(math.exp(max(-700.0, v - max_val)) for v in finite)
    return max_val + math.log(max(total, 1e-300))


def stable_softmax(logits: Sequence[float]) -> list[float]:
    """Shift-stabilized softmax returning a valid finite probability simplex."""
    if not logits:
        raise ScorerError(
            ScorerErrorCode.ERR_EMPTY_LOGITS,
            "cannot compute softmax on empty sequence",
        )
    clamped = [
        1e6 if (math.isinf(v) and v > 0) else (-1e6 if (math.isinf(v) and v < 0) else (0.0 if math.isnan(v) else float(v)))
        for v in logits
    ]
    max_val = max(clamped)
    exps = [math.exp(max(-700.0, v - max_val)) for v in clamped]
    denom = sum(exps)
    if denom <= 0.0 or not math.isfinite(denom):
        uniform = 1.0 / len(clamped)
        return [uniform for _ in clamped]
    return [e / denom for e in exps]


def _safe_scaled_norm(values: Sequence[float]) -> float:
    """Compute Euclidean norm without squaring overflow for extreme magnitudes."""
    finite = [abs(v) for v in values if math.isfinite(v)]
    if not finite:
        return 0.0
    max_v = max(finite)
    if max_v == 0.0:
        return 0.0
    if max_v > 1e100:
        return 1e6
    scaled_sq = sum((v / max_v) ** 2 for v in finite)
    return min(1e6, max_v * math.sqrt(scaled_sq))


class StableAnomalyScorer:
    """Score normalized rack telemetry while isolating ambient shifts and dead probes."""

    def __init__(
        self,
        config: AnomalyScorerConfig | None = None,
        channel_weights: Mapping[str, float] | None = None,
    ) -> None:
        self.config = config or AnomalyScorerConfig()
        self.config.validate()
        self._weights = dict(DEFAULT_CHANNEL_WEIGHTS)
        if channel_weights is not None:
            for k, v in channel_weights.items():
                self._weights[str(k)] = max(0.0, float(v))

    def _detect_ambient_shift(self, normalized: NormalizedFrame) -> bool:
        """Identify uniform inlet/outlet ambient warming that preserves thermal efficiency."""
        inlet = normalized.channels.get("inlet_temp_c")
        delta_t = normalized.channels.get("delta_t_c")
        pue = normalized.channels.get("pue")
        flow = normalized.channels.get("coolant_flow_lpm")

        if inlet is None or inlet.is_skipped or abs(inlet.z_score) < 2.2:
            return False
        if delta_t is not None and not delta_t.is_skipped and abs(delta_t.z_score) > 1.6:
            return False
        if pue is not None and not pue.is_skipped and pue.z_score > 1.5:
            return False
        if flow is not None and not flow.is_skipped and flow.z_score < -1.8:
            return False
        return True

    def _detect_thermal_runaway(
        self,
        normalized: NormalizedFrame,
        dead_assessment: DeadProbeAssessment,
    ) -> tuple[bool, float | None]:
        outlet_ch = normalized.channels.get("outlet_temp_c")
        delta_ch = normalized.channels.get("delta_t_c")
        pue_ch = normalized.channels.get("pue")
        outlet_raw = (
            outlet_ch.raw_value
            if outlet_ch is not None and not outlet_ch.is_skipped
            else dead_assessment.fallback_values.get("outlet_temp_c")
        )
        if outlet_raw is not None and outlet_raw >= self.config.runaway_outlet_temp_c:
            return True, outlet_raw
        if (
            delta_ch is not None
            and not delta_ch.is_skipped
            and delta_ch.z_score >= self.config.runaway_z_threshold
        ):
            return True, outlet_raw
        if (
            pue_ch is not None
            and not pue_ch.is_skipped
            and pue_ch.z_score >= self.config.runaway_z_threshold + 0.5
        ):
            return True, outlet_raw
        return False, outlet_raw

    def score(
        self,
        normalized: NormalizedFrame,
        dead_assessment: DeadProbeAssessment,
        moments: VectorMomentSnapshot | None = None,
    ) -> AnomalyAssessment:
        """Compute bounded anomaly probability and OOD score over healthy channels only."""
        dead_set = set(dead_assessment.dead_channels)
        ambient_shift = self._detect_ambient_shift(normalized)
        runaway, outlet_raw = self._detect_thermal_runaway(normalized, dead_assessment)

        used_channels: list[str] = []
        weighted_residuals: list[float] = []
        raw_logits: list[float] = []
        contributions: dict[str, float] = {}

        # Optional covariance-informed coupling discount between delta_t_c and pue.
        cov_boost = 1.0
        if moments is not None:
            pair = moments.covariances.get("delta_t_c:pue")
            if pair is not None and pair.count >= 8 and abs(pair.correlation) > 0.75:
                cov_boost = 1.08

        for ch_name in normalized.active_channels:
            if ch_name in dead_set:
                continue
            ch = normalized.channels[ch_name]
            if ch.is_skipped or not math.isfinite(ch.z_score):
                continue
            weight = self._weights.get(ch_name, 0.8)
            z_eff = ch.z_score
            if ambient_shift and ch_name in ("inlet_temp_c", "outlet_temp_c"):
                # Discount common-mode ambient shift so healthy efficiency stays nominal.
                z_eff = z_eff * 0.12
            if ch_name == "coolant_flow_lpm" and z_eff > 0.0:
                # Extra coolant flow is less hazardous than flow starvation.
                z_eff = z_eff * 0.45
            if ch_name == "pue" and z_eff < 0.0:
                # Better-than-baseline PUE is not degradation.
                z_eff = z_eff * 0.25

            weighted = abs(z_eff) * weight
            used_channels.append(ch_name)
            weighted_residuals.append(weighted)
            raw_logits.append(min(1e4, weighted))

        if not used_channels:
            prob = 0.96 if runaway else (0.15 if dead_assessment.quorum_met else 0.48)
            cat = (
                AnomalyCategory.THERMAL_RUNAWAY
                if runaway
                else (
                    AnomalyCategory.SENSOR_DEGRADED
                    if not dead_assessment.quorum_met
                    else AnomalyCategory.NOMINAL
                )
            )
            return AnomalyAssessment(
                event_id=normalized.event_id,
                pod_id=normalized.pod_id,
                rack_id=normalized.rack_id,
                baseline_version=normalized.baseline_version,
                anomaly_probability=prob,
                ood_distance=0.0,
                category=cat,
                channel_contributions={},
                ambient_shift_detected=ambient_shift,
                thermal_runaway_detected=runaway,
                used_channels=[],
                excluded_dead_channels=list(dead_assessment.dead_channels),
                outlet_temp_c=outlet_raw,
            )

        norm_val = _safe_scaled_norm(weighted_residuals)
        # Normalize by sqrt(active channel count) so excluding a dead probe never
        # shrinks or dilutes remaining thermal anomalies.
        rms_ood = (norm_val / math.sqrt(len(used_channels))) * cov_boost
        max_channel = max(weighted_residuals)
        combined_ood = min(1e6, 0.55 * rms_ood + 0.45 * max_channel)

        # Logit mapping centered around OOD=2.45 with smooth slope.
        logit = (combined_ood - 2.45) * 1.15
        if runaway:
            logit = max(logit, 3.2)
        if ambient_shift and not runaway:
            logit = min(logit, -1.2)
        prob = stable_sigmoid(logit, clip=self.config.score_logit_clip)

        softmax_weights = stable_softmax(raw_logits)
        for ch_name, share in zip(used_channels, softmax_weights):
            contributions[ch_name] = share

        category = self._classify_category(
            prob=prob,
            ambient_shift=ambient_shift,
            runaway=runaway,
            quorum_met=dead_assessment.quorum_met,
            normalized=normalized,
        )

        return AnomalyAssessment(
            event_id=normalized.event_id,
            pod_id=normalized.pod_id,
            rack_id=normalized.rack_id,
            baseline_version=normalized.baseline_version,
            anomaly_probability=prob,
            ood_distance=combined_ood,
            category=category,
            channel_contributions=contributions,
            ambient_shift_detected=ambient_shift,
            thermal_runaway_detected=runaway,
            used_channels=used_channels,
            excluded_dead_channels=list(dead_assessment.dead_channels),
            outlet_temp_c=outlet_raw,
        )

    def _classify_category(
        self,
        prob: float,
        ambient_shift: bool,
        runaway: bool,
        quorum_met: bool,
        normalized: NormalizedFrame,
    ) -> AnomalyCategory:
        if runaway:
            return AnomalyCategory.THERMAL_RUNAWAY
        if ambient_shift and prob < self.config.advisory_score_threshold:
            return AnomalyCategory.AMBIENT_SHIFT
        if prob >= self.config.advisory_score_threshold:
            pue = normalized.channels.get("pue")
            if pue is not None and not pue.is_skipped and pue.z_score >= 2.0:
                return AnomalyCategory.PUE_DEGRADATION
            return AnomalyCategory.PUE_DEGRADATION
        if not quorum_met:
            return AnomalyCategory.SENSOR_DEGRADED
        return AnomalyCategory.NOMINAL
