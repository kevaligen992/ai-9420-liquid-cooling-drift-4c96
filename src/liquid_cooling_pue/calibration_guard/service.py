"""Per-coolant-loop recalibration warning guard.

Design goals (see project requirements):

* **Spike robust, yet fast.** A single telemetry spike can neither raise nor
  release a recalibration warning.  A warning only escalates after a short run
  of consecutive deviating samples (default 3), so a genuine sustained thermal
  rise under load is caught immediately rather than waiting for a whole
  drift window to fill.
* **Loop/version isolation.** Every ``(pod_id, loop_id)`` keeps an independent
  state machine pinned to that loop's own active calibration version.  Two
  loops of the same pod rolling new calibrations concurrently never influence
  each other.
* **Rollback-aware re-evaluation.** Raw readings already received on the shift
  are retained in bounded per-channel rings.  When a new calibration version is
  synced (publish or rollback) the retained readings are re-scored against the
  restored reference immediately, so the next diagnostic read reflects the
  recovered calibration without waiting for new frames.
"""

from __future__ import annotations

from collections import deque
import math
import time
from typing import Iterable

from liquid_cooling_pue.dc_state_db.contracts import CoolingBaselineRecord
from liquid_cooling_pue.rack_telemetry.contracts import (
    CanonicalTelemetryFrame,
    ChannelQuality,
)

from .contracts import (
    CalibrationChannelState,
    CalibrationError,
    CalibrationErrorCode,
    CalibrationGuardConfig,
    CalibrationWarningLevel,
    CalibrationWarningReport,
)


class _ChannelCalibrationState:
    """Bounded sample ring and streak-based warning state for one channel."""

    __slots__ = (
        "channel",
        "samples",
        "deviation_streak",
        "nominal_streak",
        "warning_level",
        "latest_z",
    )

    def __init__(self, channel: str, buffer_size: int) -> None:
        self.channel = channel
        self.samples: deque[float] = deque(maxlen=buffer_size)
        self.deviation_streak = 0
        self.nominal_streak = 0
        self.warning_level: CalibrationWarningLevel = CalibrationWarningLevel.OK
        self.latest_z: float = 0.0

    def reset_state(self) -> None:
        """Reset streak/latch state while keeping the retained raw samples."""
        self.deviation_streak = 0
        self.nominal_streak = 0
        self.warning_level = CalibrationWarningLevel.OK
        self.latest_z = 0.0


class _LoopCalibrationState:
    """All per-channel calibration state for one (pod, loop)."""

    __slots__ = (
        "pod_id",
        "loop_id",
        "baseline_version",
        "means",
        "stds",
        "channels",
    )

    def __init__(self, pod_id: str, loop_id: str, baseline_version: int) -> None:
        self.pod_id = pod_id
        self.loop_id = loop_id
        self.baseline_version = baseline_version
        self.means: dict[str, float] = {}
        self.stds: dict[str, float] = {}
        self.channels: dict[str, _ChannelCalibrationState] = {}


class CalibrationGuard:
    """Emit spike-robust recalibration warnings isolated per coolant loop."""

    def __init__(self, config: CalibrationGuardConfig | None = None) -> None:
        self.config = config or CalibrationGuardConfig()
        self.config.validate()
        self._loops: dict[tuple[str, str], _LoopCalibrationState] = {}

    # ------------------------------------------------------------------ setup
    def _loop_state(self, pod_id: str, loop_id: str) -> _LoopCalibrationState:
        key = (pod_id, loop_id)
        st = self._loops.get(key)
        if st is None:
            st = _LoopCalibrationState(pod_id, loop_id, baseline_version=0)
            self._loops[key] = st
        return st

    def _channel_state(
        self, loop_state: _LoopCalibrationState, channel: str
    ) -> _ChannelCalibrationState:
        ch = loop_state.channels.get(channel)
        if ch is None:
            ch = _ChannelCalibrationState(channel, self.config.sample_buffer_size)
            loop_state.channels[channel] = ch
        return ch

    def sync_baseline(self, record: CoolingBaselineRecord) -> CalibrationWarningReport:
        """Pin a loop to a calibration version and immediately re-score retained samples.

        Raw readings received on the current shift survive the version change;
        only the reference parameters and warning latches are reset, then the
        retained ring is replayed against the new (or restored) calibration.
        """
        st = self._loop_state(record.pod_id, record.loop_id)
        st.baseline_version = int(record.baseline_version)
        st.means = {k: float(v) for k, v in record.channel_means.items()}
        st.stds = {k: float(v) for k, v in record.channel_stds.items()}
        for ch_state in st.channels.values():
            ch_state.reset_state()
        # Re-evaluate every retained reading against the restored reference.
        for channel, ch_state in st.channels.items():
            for value in list(ch_state.samples):
                self._score_sample(st, ch_state, value)
        return self.report(record.pod_id, record.loop_id)

    def active_version(self, pod_id: str, loop_id: str) -> int:
        st = self._loops.get((pod_id, loop_id))
        return st.baseline_version if st is not None else 0

    def known_loops(self, pod_id: str | None = None) -> list[tuple[str, str]]:
        if pod_id is None:
            return sorted(self._loops.keys())
        return sorted((p, l) for (p, l) in self._loops if p == pod_id)

    # --------------------------------------------------------------- evaluation
    def evaluate(
        self,
        frame: CanonicalTelemetryFrame,
        excluded_channels: Iterable[str] = (),
    ) -> CalibrationWarningReport:
        """Incorporate one canonical frame and update the loop's warning state."""
        st = self._loop_state(frame.pod_id, frame.loop_id)
        excluded = set(excluded_channels)
        for name, reading in sorted(frame.channels.items()):
            if name in excluded:
                continue
            # Stuck/missing/zero-load channels carry no calibration evidence.
            if reading.quality is not ChannelQuality.VALID or reading.value is None:
                continue
            value = float(reading.value)
            if not math.isfinite(value):
                continue
            ch_state = self._channel_state(st, name)
            ch_state.samples.append(value)
            self._score_sample(st, ch_state, value)
        return self.report(frame.pod_id, frame.loop_id)

    def _z_score(self, st: _LoopCalibrationState, channel: str, value: float) -> float | None:
        mu = st.means.get(channel)
        if mu is None:
            return None
        sigma = st.stds.get(channel, 0.0)
        scale = sigma if sigma > self.config.zero_std_floor else self.config.zero_std_floor
        return (value - mu) / scale

    def _score_sample(
        self,
        st: _LoopCalibrationState,
        ch_state: _ChannelCalibrationState,
        value: float,
    ) -> None:
        z = self._z_score(st, ch_state.channel, value)
        if z is None:
            # No reference for this channel yet: retain reading, no evidence.
            ch_state.latest_z = 0.0
            return
        ch_state.latest_z = z
        deviating = abs(z) >= self.config.deviation_z_threshold

        if deviating:
            ch_state.deviation_streak += 1
            ch_state.nominal_streak = 0
        else:
            ch_state.nominal_streak += 1
            ch_state.deviation_streak = 0

        level = ch_state.warning_level
        if level is CalibrationWarningLevel.RECALIBRATE:
            # An active warning is only released after a sustained recovery run;
            # an isolated nominal sample (or another spike) cannot clear it.
            if ch_state.nominal_streak >= self.config.clear_confirmations:
                ch_state.warning_level = CalibrationWarningLevel.OK
        elif ch_state.deviation_streak >= self.config.raise_confirmations:
            # Sustained deviation: escalate straight to actionable warning.
            ch_state.warning_level = CalibrationWarningLevel.RECALIBRATE
        elif ch_state.deviation_streak > 0:
            # Sub-confirmation deviations surface as PENDING but never latch
            # from a lone spike.
            ch_state.warning_level = CalibrationWarningLevel.PENDING
        else:
            ch_state.warning_level = CalibrationWarningLevel.OK

    # ----------------------------------------------------------------- reports
    def report(self, pod_id: str, loop_id: str) -> CalibrationWarningReport:
        st = self._loops.get((pod_id, loop_id))
        if st is None:
            raise CalibrationError(
                CalibrationErrorCode.ERR_UNKNOWN_LOOP,
                f"no calibration state for pod={pod_id!r} loop={loop_id!r}",
            )
        channel_states: dict[str, CalibrationChannelState] = {}
        worst = CalibrationWarningLevel.OK
        max_samples = 0
        rank = {
            CalibrationWarningLevel.OK: 0,
            CalibrationWarningLevel.PENDING: 1,
            CalibrationWarningLevel.RECALIBRATE: 2,
        }
        for name, ch_state in sorted(st.channels.items()):
            total = len(ch_state.samples)
            deviations = sum(
                1
                for value in ch_state.samples
                if (z := self._z_score(st, name, value)) is not None
                and abs(z) >= self.config.deviation_z_threshold
            )
            ratio = (deviations / total) if total else 0.0
            channel_states[name] = CalibrationChannelState(
                channel=name,
                warning_level=ch_state.warning_level,
                baseline_version=st.baseline_version,
                deviation_streak=ch_state.deviation_streak,
                nominal_streak=ch_state.nominal_streak,
                sample_count=total,
                latest_z_score=ch_state.latest_z,
                recent_deviation_ratio=ratio,
            )
            if rank[ch_state.warning_level] > rank[worst]:
                worst = ch_state.warning_level
            max_samples = max(max_samples, total)
        return CalibrationWarningReport(
            pod_id=pod_id,
            loop_id=loop_id,
            baseline_version=st.baseline_version,
            warning_level=worst,
            channels=channel_states,
            observed_sample_count=max_samples,
            evaluated_at=time.time(),
        )

    def report_all(self, pod_id: str | None = None) -> list[CalibrationWarningReport]:
        keys = self.known_loops(pod_id)
        return [self.report(p, l) for p, l in keys]
