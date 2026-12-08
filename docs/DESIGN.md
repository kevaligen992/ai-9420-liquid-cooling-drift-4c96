# System Design: Liquid Cooling PUE Service

## 1. Operational Context

Modern liquid-cooled GPU clusters deploy per-rack manifolds connected to row-level Cooling Distribution Units (CDUs). Each rack emits periodic telemetry containing supply/return coolant temperatures, flow rate, IT load power, total facility power, and cumulative energy counters.

In live operations, four recurring telemetry hazards degrade naive monitoring pipelines:
1. Mixed telemetry units across vendor firmware revisions (`°C` vs `K`, `L/min` vs `m³/h`, `kW` vs `W`).
2. Network jitter causing out-of-order arrivals and duplicate packet retransmissions.
3. Hardware probe lockups where a flow or temperature probe emits a constant reading for hours, distinct from genuine zero-load maintenance periods or missing telemetry frames.
4. Cumulative energy registers starting at large lifetime offsets while per-interval deltas remain small.

## 2. Module Topology and Data Flow

The codebase is organized into independent sub-packages coordinated by `liquid_cooling_pue.runtime`:

```
rack_telemetry ──► delta_moments ──► sensor_norm ────────┐
                        │                                 ├──► anomaly_scorer ──► cap_controller
                        ├──► dead_probe_guard ────────────┤                              │
                        ├──► cooling_drift ───────────────┼──────────────────────────────┤
                        └──► calibration_guard ───────────┘                              │
                                                          │                              ▼
dc_state_db (baselines, loop calibrations, quarantine, ledger, rollback) ────────────────┘
```

All cross-module dependencies form a directed acyclic graph. Every sub-package exposes typed dataclasses and error codes in `contracts.py` and stateful processing logic in `service.py`.

### 2.1 Per-Loop Calibration Guard

`calibration_guard` answers a narrower question than the pod-level anomaly pipeline: *does this specific coolant loop need a fresh calibration?*

- State is keyed by `(pod_id, loop_id)` and pinned to that loop's own calibration version, stored in the `loop_cooling_baselines` / `loop_active_version` SQLite tables. Version counters are independent per loop, so concurrent rollouts on sibling loops never collide, and loop rollouts never touch the pod-scoped throttle ledger.
- Each channel keeps a bounded raw-sample ring plus deviation/nominal streak counters. A spike alone reaches only `PENDING`; `RECALIBRATE` latches after a short consecutive deviation run (default 3 samples) and clears only after a sustained recovery run, giving both spike immunity and fast detection of real under-load drift.
- On `sync_baseline` (publish or rollback) the latches reset while the retained rings survive; the ring is immediately replayed against the restored mean/std. This makes the first diagnostic read after a rollback reflect readings already received on shift, with no wait for new frames.
- Only `VALID` finite readings are scored, and dead/quarantined channels are excluded using the same `dead_probe_guard` assessment as the main pipeline.

## 3. Baseline Version Propagation and Consistency

`dc_state_db` acts as the authoritative source of truth for per-pod cooling baselines and quarantined probe registries. Every baseline publication or rollback atomically increments `baseline_version` inside a SQLite WAL transaction guarded by an optimistic `expected_version` check.

Downstream components (`dead_probe_guard`, `sensor_norm`, `cooling_drift`, and `cap_controller`) stamp their local evaluations with the active `baseline_version`. When an operator replaces a faulty sensor or rolls back a baseline:
- `dc_state_db` persists the new version and marks prior pending or active throttling directives bound to older versions as superseded.
- `sensor_norm` and `cooling_drift` align their reference parameters to the active version before scoring subsequent frames.
- `cap_controller` rejects stale command commits whose baseline version lags the stored version.

## 4. Storage and Runtime Bounds

- Persistence uses SQLite in `WAL` journal mode under `APP_DATA_DIR` (defaulting to a temporary writable directory when unspecified).
- Ingestion reorder buffers, deduplication rings, and sliding drift windows enforce fixed upper capacities configured in `configs/profile.json`.
- Throttle commands carry an explicit `idempotency_key` so retries do not create duplicate power-cap adjustments.
