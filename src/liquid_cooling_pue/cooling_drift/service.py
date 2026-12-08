"""Sliding-window cooling efficiency drift detector immune to empty bins and flat loads."""

from __future__ import annotations

from collections import deque
import math
from typing import Iterable, Mapping, Sequence

from liquid_cooling_pue.dc_state_db.contracts import CoolingBaselineRecord
from liquid_cooling_pue.delta_moments.service import ShiftedScalarAccumulator

from .contracts import (
    ChannelDriftSnapshot,
    CoolingDriftReport,
    DriftConfig,
    DriftSeverity,
)

TRACKED_DRIFT_CHANNELS: tuple[str, ...] = ("pue", "delta_t_c", "coolant_flow_lpm")
LN_2 = math.log(2.0)


class _PodDriftState:
    """Per-pod sliding windows and reference baseline anchors."""

    def __init__(self, window_size: int) -> None:
        self.baseline_version: int = 0
        self.baseline_means: dict[str, float] = {}
        self.baseline_stds: dict[str, float] = {}
        self.reference_windows: dict[str, deque[float]] = {
            ch: deque(maxlen=window_size) for ch in TRACKED_DRIFT_CHANNELS
        }
        self.current_windows: dict[str, deque[float]] = {
            ch: deque(maxlen=window_size) for ch in TRACKED_DRIFT_CHANNELS
        }


class CoolingDriftMonitor:
    """Track cooling efficiency distribution shift safely across sparse and constant windows."""

    def __init__(self, config: DriftConfig | None = None) -> None:
        self.config = config or DriftConfig()
        self.config.validate()
        self._pods: dict[str, _PodDriftState] = {}

    def _state(self, pod_id: str) -> _PodDriftState:
        st = self._pods.get(pod_id)
        if st is None:
            st = _PodDriftState(window_size=self.config.window_size)
            self._pods[pod_id] = st
        return st

    def sync_baseline(self, record: CoolingBaselineRecord) -> None:
        """Synchronize pod drift reference to the active baseline version."""
        st = self._state(record.pod_id)
        if st.baseline_version != record.baseline_version:
            st.baseline_version = record.baseline_version
            st.baseline_means = dict(record.channel_means)
            st.baseline_stds = dict(record.channel_stds)
            for ch in TRACKED_DRIFT_CHANNELS:
                st.reference_windows[ch].clear()
                st.current_windows[ch].clear()
                if ch in record.channel_means:
                    self._seed_reference_window(
                        st.reference_windows[ch],
                        float(record.channel_means[ch]),
                        float(record.channel_stds.get(ch, 0.0)),
                    )

    def _seed_reference_window(self, window: deque[float], mean: float, std: float) -> None:
        """Populate deterministic Gaussian-like reference samples from baseline mean and std."""
        n = max(self.config.min_samples_for_drift, min(16, self.config.window_size))
        if std <= 1e-12:
            for _ in range(n):
                window.append(mean)
            return
        # Deterministic bell-shaped z-offsets concentrated near the baseline mean.
        quantiles = (
            -1.45, -1.05, -0.78, -0.55, -0.36, -0.20, -0.08, 0.0,
            0.0, 0.08, 0.20, 0.36, 0.55, 0.78, 1.05, 1.45,
        )
        for i in range(n):
            z = quantiles[i % len(quantiles)]
            window.append(mean + z * std)

    def active_version(self, pod_id: str) -> int:
        st = self._pods.get(pod_id)
        return st.baseline_version if st is not None else 0

    def observe(
        self,
        pod_id: str,
        channel_values: Mapping[str, float],
        excluded_channels: Iterable[str] = (),
    ) -> CoolingDriftReport:
        """Record healthy channel samples and evaluate sliding-window efficiency drift."""
        st = self._state(pod_id)
        excluded = set(excluded_channels)
        for ch in TRACKED_DRIFT_CHANNELS:
            if ch in excluded or ch not in channel_values:
                continue
            val = float(channel_values[ch])
            if not math.isfinite(val):
                continue
            ref_win = st.reference_windows[ch]
            cur_win = st.current_windows[ch]
            if len(ref_win) < self.config.min_samples_for_drift:
                ref_win.append(val)
            else:
                cur_win.append(val)
        return self.report(pod_id)

    def report(self, pod_id: str) -> CoolingDriftReport:
        """Compute current drift metrics for all tracked channels in a pod."""
        st = self._state(pod_id)
        snapshots: dict[str, ChannelDriftSnapshot] = {}
        drift_scores: list[float] = []
        max_fill = 0

        for ch in TRACKED_DRIFT_CHANNELS:
            ref = list(st.reference_windows[ch])
            cur = list(st.current_windows[ch])
            max_fill = max(max_fill, len(cur))
            scale_hint = st.baseline_stds.get(ch, 0.0)
            snap = self.compare_windows(ref, cur, channel=ch, scale_hint=scale_hint)
            snapshots[ch] = snap
            if snap.current_count >= self.config.min_samples_for_drift:
                drift_scores.append(snap.js_divergence)

        overall = max(drift_scores) if drift_scores else 0.0
        if overall >= self.config.critical_drift_threshold:
            severity = DriftSeverity.CRITICAL
        elif overall >= self.config.advisory_drift_threshold:
            severity = DriftSeverity.ADVISORY
        else:
            severity = DriftSeverity.STABLE

        return CoolingDriftReport(
            pod_id=pod_id,
            baseline_version=st.baseline_version,
            overall_drift=overall,
            severity=severity,
            channels=snapshots,
            window_fill=max_fill,
        )

    def compare_windows(
        self,
        reference: Sequence[float],
        current: Sequence[float],
        channel: str = "pue",
        scale_hint: float = 0.0,
    ) -> ChannelDriftSnapshot:
        """Compare two sample windows with Dirichlet-smoothed histograms and flat-window guards."""
        ref_clean = [float(v) for v in reference if math.isfinite(v)]
        cur_clean = [float(v) for v in current if math.isfinite(v)]
        if not ref_clean or not cur_clean:
            return ChannelDriftSnapshot(
                channel=channel,
                js_divergence=0.0,
                psi=0.0,
                mean_shift_sigma=0.0,
                reference_count=len(ref_clean),
                current_count=len(cur_clean),
                is_constant_window=True,
                empty_bin_count=0,
            )

        ref_acc = ShiftedScalarAccumulator()
        ref_acc.update_many(ref_clean)
        ref_snap = ref_acc.snapshot()

        cur_acc = ShiftedScalarAccumulator()
        cur_acc.update_many(cur_clean)
        cur_snap = cur_acc.snapshot()

        lo = min(ref_snap.min_val, cur_snap.min_val)
        hi = max(ref_snap.max_val, cur_snap.max_val)
        span = hi - lo
        mean_diff = abs(cur_snap.mean - ref_snap.mean)
        denom_sigma = max(ref_snap.std, scale_hint, 1e-6 * max(1.0, abs(ref_snap.mean)))
        mean_shift_sigma = min(1e4, mean_diff / denom_sigma)

        # Constant-load night window or identical flat windows: never divide by zero or emit NaN.
        if span <= 1e-12:
            return ChannelDriftSnapshot(
                channel=channel,
                js_divergence=0.0,
                psi=0.0,
                mean_shift_sigma=0.0,
                reference_count=len(ref_clean),
                current_count=len(cur_clean),
                is_constant_window=True,
                empty_bin_count=0,
            )

        # Both windows individually constant at different levels -> smooth bounded step drift.
        if ref_snap.is_zero_variance and cur_snap.is_zero_variance:
            scale = scale_hint if scale_hint > 1e-12 else max(abs(ref_snap.mean) * 0.05, 1e-6)
            rel_shift = mean_diff / scale
            bounded_js = min(1.0, 1.0 - math.exp(-0.5 * rel_shift))
            bounded_psi = min(10.0, rel_shift)
            return ChannelDriftSnapshot(
                channel=channel,
                js_divergence=bounded_js,
                psi=bounded_psi,
                mean_shift_sigma=mean_shift_sigma,
                reference_count=len(ref_clean),
                current_count=len(cur_clean),
                is_constant_window=True,
                empty_bin_count=max(0, self.config.histogram_bins - 2),
            )

        # Bound bin count relative to sample volume to avoid sparse-bin noise on small windows.
        sample_min = min(len(ref_clean), len(cur_clean))
        bins = min(self.config.histogram_bins, max(4, sample_min // 2 + 2))
        ref_counts = [0] * bins
        cur_counts = [0] * bins
        for val in ref_clean:
            idx = min(bins - 1, max(0, int(((val - lo) / span) * bins)))
            ref_counts[idx] += 1
        for val in cur_clean:
            idx = min(bins - 1, max(0, int(((val - lo) / span) * bins)))
            cur_counts[idx] += 1

        empty_bins = sum(1 for r, c in zip(ref_counts, cur_counts) if r == 0 or c == 0)
        alpha = min(self.config.smoothing_alpha, max(0.05, sample_min / (bins * 4.0)))
        ref_total = len(ref_clean) + alpha * bins
        cur_total = len(cur_clean) + alpha * bins

        js_sum = 0.0
        psi_sum = 0.0
        for r_cnt, c_cnt in zip(ref_counts, cur_counts):
            p = (r_cnt + alpha) / ref_total
            q = (c_cnt + alpha) / cur_total
            m = 0.5 * (p + q)
            js_sum += 0.5 * (p * math.log(p / m) + q * math.log(q / m))
            psi_sum += (q - p) * math.log(q / p)

        js_norm = max(0.0, min(1.0, js_sum / LN_2))
        psi_val = max(0.0, psi_sum)
        return ChannelDriftSnapshot(
            channel=channel,
            js_divergence=js_norm,
            psi=psi_val,
            mean_shift_sigma=mean_shift_sigma,
            reference_count=len(ref_clean),
            current_count=len(cur_clean),
            is_constant_window=False,
            empty_bin_count=empty_bins,
        )
