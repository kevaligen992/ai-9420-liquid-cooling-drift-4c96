"""Public exports for rack and CDU telemetry ingestion."""

from .contracts import (
    CANONICAL_CHANNELS,
    CanonicalTelemetryFrame,
    ChannelQuality,
    ChannelReading,
    IngestBatchResult,
    IngestConfig,
    RawTelemetryFrame,
    TelemetryError,
    TelemetryErrorCode,
)
from .service import BoundedTelemetryIngestor, UnitHarmonizer

__all__ = [
    "CANONICAL_CHANNELS",
    "BoundedTelemetryIngestor",
    "CanonicalTelemetryFrame",
    "ChannelQuality",
    "ChannelReading",
    "IngestBatchResult",
    "IngestConfig",
    "RawTelemetryFrame",
    "TelemetryError",
    "TelemetryErrorCode",
    "UnitHarmonizer",
]
