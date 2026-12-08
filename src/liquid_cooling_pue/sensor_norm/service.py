"""Per-pod and coolant-loop normalization preserving affine invariance and isolation."""

from __future__ import annotations

import math
from typing import Iterable, Mapping

from liquid_cooling_pue.dc_state_db.contracts import CoolingBaselineRecord
from liquid_cooling_pue.delta_moments.service import ShiftedScalarAccumulator
from liquid_cooling_pue.rack_telemetry.contracts import (
    CanonicalTelemetryFrame,
    ChannelQuality,
)

from .contracts import (
    LoopNormBaseline,
    NormalizedChannel,
    NormalizedFrame,
    NormError,
    NormErrorCode,
)


class PodLoopNormalizer:
    """Normalize telemetry channels strictly within isolated (pod_id, loop_id) scopes."""

    def __init__(self, zero_var_eps: float = 1e-12) -> None:
        self._zero_var_eps = zero_var_eps
        self._pod_baselines: dict[str, LoopNormBaseline] = {}
        self._loop_baselines: dict[tuple[str, str], LoopNormBaseline] = {}
        self._online_stats: dict[tuple[str, str], dict[str, ShiftedScalarAccumulator]] = {}

    def sync_baseline(self, record: CoolingBaselineRecord) -> LoopNormBaseline:
        """Synchronize pod/loop baseline parameters to the latest version from storage."""
        loop_base = LoopNormBaseline(
            pod_id=record.pod_id,
            loop_id=record.loop_id,
            baseline_version=record.baseline_version,
            means=dict(record.channel_means),
            stds=dict(record.channel_stds),
        )
        prev = self._pod_baselines.get(record.pod_id)
        if prev is None or prev.baseline_version != record.baseline_version:
            # Drop stale online fallback accumulators for this pod when version changes.
            stale_keys = [k for k in self._online_stats if k[0] == record.pod_id]
            for key in stale_keys:
                del self._online_stats[key]
        self._pod_baselines[record.pod_id] = loop_base
        self._loop_baselines[(record.pod_id, record.loop_id)] = loop_base
        return loop_base

    def register_loop_baseline(self, baseline: LoopNormBaseline) -> None:
        """Register an explicit loop-scoped baseline without touching other pods/loops."""
        self._loop_baselines[(baseline.pod_id, baseline.loop_id)] = baseline
        if baseline.pod_id not in self._pod_baselines:
            self._pod_baselines[baseline.pod_id] = baseline

    def active_version(self, pod_id: str, loop_id: str | None = None) -> int:
        if loop_id is not None and (pod_id, loop_id) in self._loop_baselines:
            return self._loop_baselines[(pod_id, loop_id)].baseline_version
        base = self._pod_baselines.get(pod_id)
        return base.baseline_version if base is not None else 0

    def get_baseline(self, pod_id: str, loop_id: str) -> LoopNormBaseline | None:
        scoped = self._loop_baselines.get((pod_id, loop_id))
        if scoped is not None:
            return scoped
        return self._pod_baselines.get(pod_id)

    def _update_online(self, pod_id: str, loop_id: str, channel: str, value: float) -> float:
        scope = self._online_stats.setdefault((pod_id, loop_id), {})
        acc = scope.get(channel)
        if acc is None:
            acc = ShiftedScalarAccumulator(zero_var_eps=self._zero_var_eps)
            scope[channel] = acc
        acc.update(value)
        return acc.snapshot().std

    def _get_online_moments(
        self,
        pod_id: str,
        loop_id: str,
        channel: str,
    ) -> tuple[float, float, int]:
        scope = self._online_stats.get((pod_id, loop_id))
        if not scope or channel not in scope:
            return 0.0, 0.0, 0
        snap = scope[channel].snapshot()
        return snap.mean, snap.std, snap.count

    def normalize(
        self,
        frame: CanonicalTelemetryFrame,
        excluded_channels: Iterable[str] = (),
        update_online: bool = True,
    ) -> NormalizedFrame:
        """Normalize a canonical frame using its pod/loop baseline, excluding dead probes."""
        excluded = set(excluded_channels)
        baseline = self.get_baseline(frame.pod_id, frame.loop_id)
        version = baseline.baseline_version if baseline is not None else 0
        norm_channels: dict[str, NormalizedChannel] = {}
        active: list[str] = []
        skipped: list[str] = []

        for name, reading in sorted(frame.channels.items()):
            if name in excluded or reading.quality is ChannelQuality.PROBE_STUCK:
                norm_channels[name] = NormalizedChannel(
                    channel=name,
                    raw_value=reading.value,
                    z_score=0.0,
                    is_skipped=True,
                    skip_reason="DEAD_PROBE",
                )
                skipped.append(name)
                continue
            if reading.quality is ChannelQuality.ZERO_LOAD:
                norm_channels[name] = NormalizedChannel(
                    channel=name,
                    raw_value=reading.value,
                    z_score=0.0,
                    is_skipped=True,
                    skip_reason="ZERO_LOAD",
                )
                skipped.append(name)
                continue
            if reading.quality is ChannelQuality.MISSING or reading.value is None:
                norm_channels[name] = NormalizedChannel(
                    channel=name,
                    raw_value=None,
                    z_score=0.0,
                    is_skipped=True,
                    skip_reason="MISSING",
                )
                skipped.append(name)
                continue

            val = float(reading.value)
            mu, sigma = self._resolve_mu_sigma(frame.pod_id, frame.loop_id, name, baseline)
            if update_online:
                online_std = self._update_online(frame.pod_id, frame.loop_id, name, val)
            else:
                _, online_std, _ = self._get_online_moments(frame.pod_id, frame.loop_id, name)

            if sigma is None or mu is None:
                norm_channels[name] = NormalizedChannel(
                    channel=name,
                    raw_value=val,
                    z_score=0.0,
                    is_skipped=True,
                    skip_reason="UNINITIALIZED_BASELINE",
                )
                skipped.append(name)
                continue

            diff = val - mu
            if sigma > self._zero_var_eps:
                z_val = diff / sigma
                norm_channels[name] = NormalizedChannel(
                    channel=name,
                    raw_value=val,
                    z_score=z_val,
                    is_skipped=False,
                )
                active.append(name)
                continue

            # Baseline std is zero or near-zero: avoid division by zero.
            tol = self._zero_var_eps * max(1.0, abs(mu))
            if abs(diff) <= tol:
                norm_channels[name] = NormalizedChannel(
                    channel=name,
                    raw_value=val,
                    z_score=0.0,
                    is_skipped=True,
                    skip_reason="ZERO_VARIANCE",
                )
                skipped.append(name)
            elif online_std > self._zero_var_eps:
                z_val = diff / online_std
                norm_channels[name] = NormalizedChannel(
                    channel=name,
                    raw_value=val,
                    z_score=z_val,
                    is_skipped=False,
                )
                active.append(name)
            else:
                # Scale-free fallback so genuine departure from a constant reference is preserved.
                scale = max(abs(mu), 1.0)
                z_val = (diff / scale) * 10.0
                norm_channels[name] = NormalizedChannel(
                    channel=name,
                    raw_value=val,
                    z_score=z_val,
                    is_skipped=False,
                )
                active.append(name)

        return NormalizedFrame(
            event_id=frame.event_id,
            pod_id=frame.pod_id,
            rack_id=frame.rack_id,
            loop_id=frame.loop_id,
            ts=frame.ts,
            baseline_version=version,
            channels=norm_channels,
            active_channels=active,
            skipped_channels=skipped,
        )

    def _resolve_mu_sigma(
        self,
        pod_id: str,
        loop_id: str,
        channel: str,
        baseline: LoopNormBaseline | None,
    ) -> tuple[float | None, float | None]:
        if baseline is not None and channel in baseline.means:
            mu = float(baseline.means[channel])
            sigma = float(baseline.stds.get(channel, 0.0))
            return mu, sigma
        o_mean, o_std, o_count = self._get_online_moments(pod_id, loop_id, channel)
        if o_count >= 2:
            return o_mean, o_std
        return None, None

    @staticmethod
    def transform_baseline_affine(
        baseline: LoopNormBaseline,
        scales: Mapping[str, float],
        shifts: Mapping[str, float],
    ) -> LoopNormBaseline:
        """Apply positive affine transformation x' = scale * x + shift to a baseline."""
        new_means: dict[str, float] = {}
        new_stds: dict[str, float] = {}
        for ch, mu in baseline.means.items():
            scale = float(scales.get(ch, 1.0))
            shift = float(shifts.get(ch, 0.0))
            if not math.isfinite(scale) or scale <= 0.0 or not math.isfinite(shift):
                raise NormError(
                    NormErrorCode.ERR_INVALID_AFFINE,
                    f"invalid affine parameters for {ch}: scale={scale}, shift={shift}",
                )
            new_means[ch] = mu * scale + shift
            new_stds[ch] = baseline.stds.get(ch, 0.0) * scale
        return LoopNormBaseline(
            pod_id=baseline.pod_id,
            loop_id=baseline.loop_id,
            baseline_version=baseline.baseline_version,
            means=new_means,
            stds=new_stds,
        )
