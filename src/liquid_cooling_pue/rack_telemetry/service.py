"""Bounded out-of-order telemetry ingestion and unit harmonization service."""

from __future__ import annotations

from collections import OrderedDict
import heapq
import math
from typing import Any, Iterable

from .contracts import (
    CanonicalTelemetryFrame,
    ChannelQuality,
    ChannelReading,
    IngestBatchResult,
    IngestConfig,
    RawTelemetryFrame,
    TelemetryError,
    TelemetryErrorCode,
)

KELVIN_OFFSET = 273.15
M3H_TO_LPM = 1000.0 / 60.0
STUCK_FLAG_TOKENS = frozenset({"STUCK", "DEAD", "FLATLINE", "PROBE_STUCK"})
MISSING_FLAG_TOKENS = frozenset({"MISSING", "OFFLINE", "DISCONNECTED"})


class UnitHarmonizer:
    """Convert heterogeneous thermal, flow, and power units into canonical units."""

    @staticmethod
    def _is_finite(value: float | None) -> bool:
        return value is not None and math.isfinite(value)

    @staticmethod
    def convert_temperature_c(value: float, unit: str) -> float:
        normalized = unit.strip().lower()
        if normalized in ("c", "degc", "celsius", "°c"):
            return value
        if normalized in ("k", "kelvin"):
            return value - KELVIN_OFFSET
        raise TelemetryError(
            TelemetryErrorCode.ERR_INVALID_UNIT,
            f"unsupported temperature unit: {unit!r}",
        )

    @staticmethod
    def convert_flow_lpm(value: float, unit: str) -> float:
        normalized = unit.strip().lower().replace(" ", "")
        if normalized in ("l/min", "lpm"):
            return value
        if normalized in ("m3/h", "m^3/h", "m³/h", "m3h"):
            return value * M3H_TO_LPM
        raise TelemetryError(
            TelemetryErrorCode.ERR_INVALID_UNIT,
            f"unsupported flow unit: {unit!r}",
        )

    @staticmethod
    def convert_power_kw(value: float, unit: str) -> float:
        normalized = unit.strip().lower()
        if normalized == "kw":
            return value
        if normalized == "w":
            return value / 1000.0
        raise TelemetryError(
            TelemetryErrorCode.ERR_INVALID_UNIT,
            f"unsupported power unit: {unit!r}",
        )

    def _classify_scalar(
        self,
        channel_name: str,
        raw_value: float | None,
        unit: str,
        converter: Any,
        probe_flags: dict[str, str],
        allow_zero_load: bool = False,
    ) -> ChannelReading:
        flag = probe_flags.get(channel_name, "").upper()
        if flag in MISSING_FLAG_TOKENS:
            return ChannelReading(value=None, quality=ChannelQuality.MISSING, source_unit=unit)
        if not self._is_finite(raw_value):
            if flag in STUCK_FLAG_TOKENS:
                return ChannelReading(
                    value=None,
                    quality=ChannelQuality.PROBE_STUCK,
                    source_unit=unit,
                )
            return ChannelReading(value=None, quality=ChannelQuality.MISSING, source_unit=unit)
        converted = float(converter(float(raw_value), unit))
        if not math.isfinite(converted):
            return ChannelReading(value=None, quality=ChannelQuality.MISSING, source_unit=unit)
        if flag in STUCK_FLAG_TOKENS:
            return ChannelReading(
                value=converted,
                quality=ChannelQuality.PROBE_STUCK,
                source_unit=unit,
            )
        if allow_zero_load and converted == 0.0:
            return ChannelReading(
                value=0.0,
                quality=ChannelQuality.ZERO_LOAD,
                source_unit=unit,
            )
        return ChannelReading(value=converted, quality=ChannelQuality.VALID, source_unit=unit)

    def harmonize(self, frame: RawTelemetryFrame) -> CanonicalTelemetryFrame:
        """Convert a raw telemetry frame into canonical units and tri-state qualities."""
        if not math.isfinite(frame.ts):
            raise TelemetryError(
                TelemetryErrorCode.ERR_INVALID_FRAME,
                f"non-finite timestamp in frame {frame.event_id}",
            )
        flags = frame.probe_flags
        inlet = self._classify_scalar(
            "inlet_temp_c",
            frame.inlet_temp,
            frame.temp_unit,
            self.convert_temperature_c,
            flags,
        )
        outlet = self._classify_scalar(
            "outlet_temp_c",
            frame.outlet_temp,
            frame.temp_unit,
            self.convert_temperature_c,
            flags,
        )
        flow = self._classify_scalar(
            "coolant_flow_lpm",
            frame.coolant_flow,
            frame.flow_unit,
            self.convert_flow_lpm,
            flags,
        )
        it_power = self._classify_scalar(
            "it_power_kw",
            frame.it_power,
            frame.power_unit,
            self.convert_power_kw,
            flags,
            allow_zero_load=True,
        )
        facility_power = self._classify_scalar(
            "facility_power_kw",
            frame.facility_power,
            frame.power_unit,
            self.convert_power_kw,
            flags,
            allow_zero_load=True,
        )
        delta_t = self._derive_delta_t(inlet, outlet, flags)
        pue = self._derive_pue(it_power, facility_power, flags)
        energy_val, energy_quality = self._classify_energy(
            frame.cumulative_energy_kwh,
            flags,
        )
        channels = {
            "inlet_temp_c": inlet,
            "outlet_temp_c": outlet,
            "delta_t_c": delta_t,
            "coolant_flow_lpm": flow,
            "it_power_kw": it_power,
            "facility_power_kw": facility_power,
            "pue": pue,
        }
        return CanonicalTelemetryFrame(
            event_id=frame.event_id,
            pod_id=frame.pod_id,
            rack_id=frame.rack_id,
            loop_id=frame.loop_id,
            ts=frame.ts,
            channels=channels,
            cumulative_energy_kwh=energy_val,
            energy_quality=energy_quality,
        )

    def _derive_delta_t(
        self,
        inlet: ChannelReading,
        outlet: ChannelReading,
        flags: dict[str, str],
    ) -> ChannelReading:
        explicit = flags.get("delta_t_c", "").upper()
        if explicit in STUCK_FLAG_TOKENS:
            val = (
                outlet.value - inlet.value
                if outlet.value is not None and inlet.value is not None
                else None
            )
            return ChannelReading(value=val, quality=ChannelQuality.PROBE_STUCK, source_unit="C")
        if inlet.quality is ChannelQuality.MISSING or outlet.quality is ChannelQuality.MISSING:
            return ChannelReading(value=None, quality=ChannelQuality.MISSING, source_unit="C")
        if inlet.value is None or outlet.value is None:
            return ChannelReading(value=None, quality=ChannelQuality.MISSING, source_unit="C")
        delta = outlet.value - inlet.value
        if (
            inlet.quality is ChannelQuality.PROBE_STUCK
            and outlet.quality is ChannelQuality.PROBE_STUCK
        ):
            return ChannelReading(value=delta, quality=ChannelQuality.PROBE_STUCK, source_unit="C")
        return ChannelReading(value=delta, quality=ChannelQuality.VALID, source_unit="C")

    def _derive_pue(
        self,
        it_power: ChannelReading,
        facility_power: ChannelReading,
        flags: dict[str, str],
    ) -> ChannelReading:
        explicit = flags.get("pue", "").upper()
        if explicit in STUCK_FLAG_TOKENS:
            return ChannelReading(value=None, quality=ChannelQuality.PROBE_STUCK, source_unit="ratio")
        if (
            it_power.quality is ChannelQuality.MISSING
            or facility_power.quality is ChannelQuality.MISSING
        ):
            return ChannelReading(value=None, quality=ChannelQuality.MISSING, source_unit="ratio")
        if (
            it_power.quality is ChannelQuality.PROBE_STUCK
            or facility_power.quality is ChannelQuality.PROBE_STUCK
        ):
            return ChannelReading(value=None, quality=ChannelQuality.PROBE_STUCK, source_unit="ratio")
        if it_power.quality is ChannelQuality.ZERO_LOAD or (
            it_power.value is not None and it_power.value <= 0.0
        ):
            return ChannelReading(value=None, quality=ChannelQuality.ZERO_LOAD, source_unit="ratio")
        if it_power.value is None or facility_power.value is None:
            return ChannelReading(value=None, quality=ChannelQuality.MISSING, source_unit="ratio")
        ratio = facility_power.value / it_power.value
        if not math.isfinite(ratio) or ratio < 0.0:
            return ChannelReading(value=None, quality=ChannelQuality.MISSING, source_unit="ratio")
        return ChannelReading(value=ratio, quality=ChannelQuality.VALID, source_unit="ratio")

    def _classify_energy(
        self,
        raw_kwh: float | None,
        flags: dict[str, str],
    ) -> tuple[float | None, ChannelQuality]:
        flag = flags.get("cumulative_energy_kwh", "").upper()
        if flag in MISSING_FLAG_TOKENS or not self._is_finite(raw_kwh):
            if flag in STUCK_FLAG_TOKENS:
                return None, ChannelQuality.PROBE_STUCK
            return None, ChannelQuality.MISSING
        val = float(raw_kwh)
        if flag in STUCK_FLAG_TOKENS:
            return val, ChannelQuality.PROBE_STUCK
        if val == 0.0:
            return 0.0, ChannelQuality.ZERO_LOAD
        return val, ChannelQuality.VALID


class _PodBufferState:
    """Bounded per-pod reorder heap and watermark tracker."""

    def __init__(self) -> None:
        self.heap: list[tuple[float, str, CanonicalTelemetryFrame]] = []
        self.max_seen_ts: float = -math.inf
        self.watermark_ts: float = -math.inf


class BoundedTelemetryIngestor:
    """Deduplicating, bounded out-of-order rack telemetry ingestor."""

    def __init__(
        self,
        config: IngestConfig | None = None,
        harmonizer: UnitHarmonizer | None = None,
    ) -> None:
        self.config = config or IngestConfig()
        self.config.validate()
        self.harmonizer = harmonizer or UnitHarmonizer()
        self._seen_events: OrderedDict[str, float] = OrderedDict()
        self._pod_states: dict[str, _PodBufferState] = {}

    def _remember_event(self, event_id: str, ts: float) -> bool:
        if event_id in self._seen_events:
            self._seen_events.move_to_end(event_id)
            return False
        self._seen_events[event_id] = ts
        while len(self._seen_events) > self.config.dedup_cache_size:
            self._seen_events.popitem(last=False)
        return True

    def _pod_state(self, pod_id: str) -> _PodBufferState:
        state = self._pod_states.get(pod_id)
        if state is None:
            state = _PodBufferState()
            self._pod_states[pod_id] = state
        return state

    def ingest_batch(
        self,
        frames: Iterable[RawTelemetryFrame | dict[str, Any]],
        flush: bool = False,
    ) -> IngestBatchResult:
        """Ingest raw frames with bounded deduplication and timestamp reordering."""
        result = IngestBatchResult()
        touched_pods: set[str] = set()
        for item in frames:
            raw = item if isinstance(item, RawTelemetryFrame) else RawTelemetryFrame.from_dict(item)
            if not self._remember_event(raw.event_id, raw.ts):
                result.duplicates.append(raw.event_id)
                continue
            canonical = self.harmonizer.harmonize(raw)
            state = self._pod_state(canonical.pod_id)
            touched_pods.add(canonical.pod_id)
            if state.watermark_ts > -math.inf and canonical.ts < state.watermark_ts:
                result.dropped_late.append(canonical.event_id)
                continue
            if canonical.ts > state.max_seen_ts:
                state.max_seen_ts = canonical.ts
                state.watermark_ts = state.max_seen_ts - self.config.max_lateness_sec
            heapq.heappush(state.heap, (canonical.ts, canonical.event_id, canonical))
            while len(state.heap) > self.config.reorder_window_size:
                _, _, emitted = heapq.heappop(state.heap)
                result.accepted.append(emitted)
        if flush:
            for pod_id in sorted(touched_pods):
                result.accepted.extend(self.flush_pod(pod_id))
        result.accepted.sort(key=lambda frame: (frame.pod_id, frame.ts, frame.event_id))
        result.buffered_count = sum(len(s.heap) for s in self._pod_states.values())
        active_watermarks = [
            s.watermark_ts for s in self._pod_states.values() if s.watermark_ts > -math.inf
        ]
        result.watermark_ts = max(active_watermarks) if active_watermarks else 0.0
        return result

    def flush_pod(self, pod_id: str) -> list[CanonicalTelemetryFrame]:
        """Drain all buffered frames for a pod in timestamp order."""
        state = self._pod_states.get(pod_id)
        if state is None:
            return []
        drained: list[CanonicalTelemetryFrame] = []
        while state.heap:
            _, _, frame = heapq.heappop(state.heap)
            drained.append(frame)
        return drained

    def buffered_size(self, pod_id: str | None = None) -> int:
        if pod_id is not None:
            state = self._pod_states.get(pod_id)
            return len(state.heap) if state is not None else 0
        return sum(len(s.heap) for s in self._pod_states.values())

    def dedup_cache_size(self) -> int:
        return len(self._seen_events)
