"""Dead/stuck zero-variance probe detector and redundant-loop fallback estimator."""

from __future__ import annotations

from collections import deque
import statistics
from typing import Iterable, Mapping

from liquid_cooling_pue.dc_state_db.contracts import (
    CoolingBaselineRecord,
    QuarantineRecord,
)
from liquid_cooling_pue.delta_moments.service import ShiftedScalarAccumulator
from liquid_cooling_pue.rack_telemetry.contracts import (
    CanonicalTelemetryFrame,
    ChannelQuality,
)

from .contracts import (
    DeadProbeAssessment,
    DeadProbeConfig,
    ProbeDiagnostic,
    ProbeHealthStatus,
)


class _ChannelWindow:
    """Bounded per-probe sample history for flatline and zero-variance checks."""

    def __init__(self, maxlen: int) -> None:
        self.samples: deque[float] = deque(maxlen=maxlen)
        self.last_value: float | None = None
        self.consecutive_identical: int = 0
        self.quarantined: bool = False
        self.reason: str = ""
        self.stuck_value: float | None = None

    def reset(self) -> None:
        self.samples.clear()
        self.last_value = None
        self.consecutive_identical = 0
        self.quarantined = False
        self.reason = ""
        self.stuck_value = None


class DeadProbeGuard:
    """Detect zero-variance dead probes, isolate them, and estimate robust fallbacks."""

    def __init__(self, config: DeadProbeConfig | None = None) -> None:
        self.config = config or DeadProbeConfig()
        self.config.validate()
        self._windows: dict[tuple[str, str, str], _ChannelWindow] = {}
        self._pod_versions: dict[str, int] = {}
        self._pod_baseline_means: dict[str, dict[str, float]] = {}
        self._loop_peer_latest: dict[tuple[str, str, str], dict[str, float]] = {}
        self._persisted_quarantine: dict[str, set[tuple[str, str]]] = {}

    def sync_pod_state(
        self,
        baseline: CoolingBaselineRecord | None,
        quarantines: Iterable[QuarantineRecord] = (),
    ) -> None:
        """Align guard state to the active baseline version and quarantine registry."""
        if baseline is None:
            return
        pod_id = baseline.pod_id
        prev_ver = self._pod_versions.get(pod_id, 0)
        self._pod_versions[pod_id] = baseline.baseline_version
        self._pod_baseline_means[pod_id] = dict(baseline.channel_means)

        active_set: set[tuple[str, str]] = set()
        cleared_set: set[tuple[str, str]] = set()
        for q in quarantines:
            if q.pod_id != pod_id:
                continue
            if q.status == "ACTIVE":
                active_set.add((q.rack_id, q.channel))
            else:
                cleared_set.add((q.rack_id, q.channel))
        self._persisted_quarantine[pod_id] = active_set

        if prev_ver != baseline.baseline_version:
            # Clear stale probe windows for replaced sensors or version rollbacks.
            for rack_id, channel in cleared_set:
                win = self._windows.get((pod_id, rack_id, channel))
                if win is not None:
                    win.reset()
            for (p_id, r_id, ch), win in self._windows.items():
                if p_id == pod_id and (r_id, ch) not in active_set:
                    if win.quarantined and prev_ver > 0:
                        win.reset()

    def active_version(self, pod_id: str) -> int:
        return self._pod_versions.get(pod_id, 0)

    def _window(self, pod_id: str, rack_id: str, channel: str) -> _ChannelWindow:
        key = (pod_id, rack_id, channel)
        win = self._windows.get(key)
        if win is None:
            win = _ChannelWindow(maxlen=self.config.window_size)
            self._windows[key] = win
        return win

    def _window_variance(self, values: Iterable[float]) -> float:
        acc = ShiftedScalarAccumulator(zero_var_eps=self.config.flatline_variance_epsilon)
        acc.update_many(values)
        return acc.snapshot().population_variance

    def _estimate_fallback(
        self,
        frame: CanonicalTelemetryFrame,
        channel: str,
        healthy_now: Mapping[str, float],
    ) -> tuple[float | None, str]:
        # 1. Redundant healthy peer racks in the same pod and coolant loop (median is outlier-safe).
        peer_map = self._loop_peer_latest.get((frame.pod_id, frame.loop_id, channel), {})
        peer_vals = [val for r_id, val in peer_map.items() if r_id != frame.rack_id]
        if peer_vals:
            return float(statistics.median(peer_vals)), "loop_peer_median"

        # 2. Thermodynamic or power conservation fallback from healthy sibling channels.
        if (
            channel == "delta_t_c"
            and "outlet_temp_c" in healthy_now
            and "inlet_temp_c" in healthy_now
        ):
            return healthy_now["outlet_temp_c"] - healthy_now["inlet_temp_c"], "thermal_balance"
        if (
            channel == "pue"
            and "facility_power_kw" in healthy_now
            and "it_power_kw" in healthy_now
            and healthy_now["it_power_kw"] > 0.0
        ):
            return healthy_now["facility_power_kw"] / healthy_now["it_power_kw"], "power_balance"

        # 3. Active baseline reference mean for the pod.
        base_means = self._pod_baseline_means.get(frame.pod_id, {})
        if channel in base_means:
            return float(base_means[channel]), "baseline_reference"
        return None, "unavailable"

    def evaluate(self, frame: CanonicalTelemetryFrame) -> DeadProbeAssessment:
        """Inspect all channels of a frame, quarantine dead probes, and build fallbacks."""
        version = self._pod_versions.get(frame.pod_id, 0)
        persisted = self._persisted_quarantine.get(frame.pod_id, set())

        dead_channels: list[str] = []
        newly_quarantined: list[str] = []
        healthy_channels: list[str] = []
        healthy_now: dict[str, float] = {}
        preliminary: dict[str, tuple[ProbeHealthStatus, _ChannelWindow, float, str]] = {}

        for channel, reading in sorted(frame.channels.items()):
            win = self._window(frame.pod_id, frame.rack_id, channel)
            was_quarantined = win.quarantined or ((frame.rack_id, channel) in persisted)

            if reading.quality is ChannelQuality.PROBE_STUCK:
                win.quarantined = True
                win.reason = "hardware_probe_stuck_flag"
                win.stuck_value = reading.value
                dead_channels.append(channel)
                if not was_quarantined:
                    newly_quarantined.append(channel)
                preliminary[channel] = (
                    ProbeHealthStatus.QUARANTINED_DEAD,
                    win,
                    0.0,
                    win.reason,
                )
                continue

            # Preserve ZERO_LOAD and MISSING as non-dead operational states.
            if reading.quality in (ChannelQuality.MISSING, ChannelQuality.ZERO_LOAD) or (
                reading.value is None
            ):
                if was_quarantined:
                    dead_channels.append(channel)
                    preliminary[channel] = (
                        ProbeHealthStatus.QUARANTINED_DEAD,
                        win,
                        0.0,
                        win.reason or "persisted_quarantine",
                    )
                else:
                    preliminary[channel] = (
                        ProbeHealthStatus.HEALTHY,
                        win,
                        0.0,
                        reading.quality.value.lower(),
                    )
                continue

            val = float(reading.value)
            if (frame.rack_id, channel) in persisted:
                win.quarantined = True
                win.reason = win.reason or "persisted_quarantine"
                win.stuck_value = val if win.stuck_value is None else win.stuck_value
                dead_channels.append(channel)
                preliminary[channel] = (
                    ProbeHealthStatus.QUARANTINED_DEAD,
                    win,
                    0.0,
                    win.reason,
                )
                continue

            if (
                win.last_value is not None
                and abs(val - win.last_value) <= self.config.flatline_variance_epsilon
            ):
                win.consecutive_identical += 1
            else:
                win.consecutive_identical = 1
            win.last_value = val
            win.samples.append(val)
            win_var = self._window_variance(win.samples) if len(win.samples) >= 2 else 0.0

            flatline_by_run = win.consecutive_identical >= self.config.max_consecutive_identical
            flatline_by_var = (
                len(win.samples) >= self.config.min_window_samples
                and win_var <= self.config.flatline_variance_epsilon
            )
            if flatline_by_run or flatline_by_var:
                win.quarantined = True
                win.stuck_value = val
                win.reason = (
                    "consecutive_flatline" if flatline_by_run else "zero_variance_window"
                )
                dead_channels.append(channel)
                if not was_quarantined:
                    newly_quarantined.append(channel)
                preliminary[channel] = (
                    ProbeHealthStatus.QUARANTINED_DEAD,
                    win,
                    win_var,
                    win.reason,
                )
            elif win.consecutive_identical >= max(2, self.config.max_consecutive_identical - 2):
                healthy_channels.append(channel)
                healthy_now[channel] = val
                preliminary[channel] = (
                    ProbeHealthStatus.SUSPECT_FLATLINE,
                    win,
                    win_var,
                    "elevated_repeat_count",
                )
            else:
                healthy_channels.append(channel)
                healthy_now[channel] = val
                preliminary[channel] = (
                    ProbeHealthStatus.HEALTHY,
                    win,
                    win_var,
                    "nominal",
                )

        # Record healthy observations for redundant peer-rack fallback estimation.
        for ch, val in healthy_now.items():
            peers = self._loop_peer_latest.setdefault((frame.pod_id, frame.loop_id, ch), {})
            peers[frame.rack_id] = val

        fallback_values: dict[str, float] = {}
        diagnostics: dict[str, ProbeDiagnostic] = {}
        for channel, (status, win, win_var, reason) in preliminary.items():
            fb_val: float | None = None
            fb_src = "none"
            if status is ProbeHealthStatus.QUARANTINED_DEAD:
                fb_val, fb_src = self._estimate_fallback(frame, channel, healthy_now)
                if fb_val is not None:
                    fallback_values[channel] = fb_val
            diagnostics[channel] = ProbeDiagnostic(
                pod_id=frame.pod_id,
                rack_id=frame.rack_id,
                channel=channel,
                status=status,
                consecutive_identical=win.consecutive_identical,
                window_variance=win_var,
                stuck_value=win.stuck_value,
                fallback_estimate=fb_val,
                fallback_source=fb_src,
                baseline_version=version,
                reason=reason,
            )

        evaluated_count = len(healthy_channels) + len(dead_channels)
        healthy_ratio = (len(healthy_channels) / evaluated_count) if evaluated_count > 0 else 1.0
        quorum_met = healthy_ratio >= self.config.min_healthy_channel_ratio and (
            len(healthy_channels) > 0 or evaluated_count == 0
        )

        return DeadProbeAssessment(
            event_id=frame.event_id,
            pod_id=frame.pod_id,
            rack_id=frame.rack_id,
            loop_id=frame.loop_id,
            baseline_version=version,
            dead_channels=dead_channels,
            newly_quarantined=newly_quarantined,
            healthy_channels=healthy_channels,
            healthy_ratio=healthy_ratio,
            quorum_met=quorum_met,
            fallback_values=fallback_values,
            diagnostics=diagnostics,
        )

    def reset_probe(self, pod_id: str, rack_id: str, channel: str) -> None:
        win = self._windows.get((pod_id, rack_id, channel))
        if win is not None:
            win.reset()
        persisted = self._persisted_quarantine.get(pod_id)
        if persisted is not None:
            persisted.discard((rack_id, channel))
