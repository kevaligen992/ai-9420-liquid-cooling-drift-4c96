# Interface and Data Specification

## 1. Canonical Telemetry Units

All inbound telemetry frames are converted into canonical SI-adjacent units during ingestion:
- Temperature: Celsius (`°C`), converted from Kelvin when `temp_unit == "K"`.
- Coolant flow: Liters per minute (`L/min`), converted from `m³/h` (`m3/h`) when specified.
- Power: Kilowatts (`kW`), converted from Watts (`W`) when specified.
- Derived fields: `delta_t_c = outlet_temp_c - inlet_temp_c`, and `pue = facility_power_kw / it_power_kw` when IT power is strictly positive.

## 2. Channel State Classification

Each telemetry channel carries an explicit tri-state quality marker:
- `VALID`: Numeric sample within finite bounds.
- `ZERO_LOAD`: Verified zero power/load reading during idle or maintenance windows; preserved as a valid operational state rather than missing data.
- `MISSING`: Absent, null, or non-finite reading omitted from sample accumulation.
- `PROBE_STUCK`: Explicitly flagged by probe hardware diagnostics or quarantined by the flatline detector.

## 3. Control Action Levels

`cap_controller` emits one of four discrete rack/CDU actions:
- `NOMINAL`: Normal operation; rack retains configured nominal power cap.
- `ADVISORY`: Elevated anomaly or efficiency drift signal; operator alert without immediate compute reduction.
- `THROTTLE_RACK`: Sustained cooling anomaly or high PUE degradation; applies configured rack power-cap reduction.
- `ISOLATE_CDU`: Severe thermal runaway or outlet coolant limit breach; triggers aggressive power cap and CDU loop isolation flag.

## 4. HTTP Contract

### `POST /api/v1/pods/{pod_id}/telemetry`
Accepts either a single telemetry object or `{"frames": [...]}`. Returns per-frame ingestion status, active dead-probe quarantine summary, anomaly diagnostics, drift index, and evaluated control decision.

### `GET /api/v1/pods/{pod_id}/diagnostics`
Returns the pod's active baseline version, streaming channel moments, recent drift metric, latest anomaly score, and active power-cap decision.

### `GET /api/v1/pods/{pod_id}/dead-probes`
Returns active quarantined probes and historical quarantine events for the specified pod.

### `POST /api/v1/cooling-baselines`
Publishes a new baseline version (requiring `expected_version` when updating an existing pod baseline) or rolls back to a prior version when `rollback_to_version` is provided. Returns HTTP `409 Conflict` on optimistic version mismatch.

### `GET /api/v1/pods/{pod_id}/loops/{loop_id}/calibration`
Returns the per-coolant-loop recalibration warning: the loop's active calibration version, a loop-level `warning_level` (`OK` / `PENDING` / `RECALIBRATE`), per-channel deviation streaks, retained sample counts, and latest z-scores. State is isolated per `(pod_id, loop_id)`.

### `POST /api/v1/pods/{pod_id}/loops/{loop_id}/calibration`
Publishes a loop-scoped calibration version (with optimistic `expected_version`) or, when `rollback_to_version` is present, restores a prior loop calibration as a new monotonic version. The version sequence is independent per loop, so sibling loops can roll out calibrations concurrently. On every version change the guard immediately re-scores readings already received this shift against the restored reference and returns the refreshed warning.

## 6. Recalibration Warning Semantics

The `calibration_guard` helps the on-duty operator decide whether each coolant loop needs recalibration, independent of the pod-level power-cap pipeline:

- **Spike immunity.** A single deviating sample only reaches `PENDING`; a warning latches at `RECALIBRATE` only after `raise_confirmations` (default 3) consecutive deviating samples. An active warning is released only after `clear_confirmations` consecutive in-tolerance samples, so an isolated spike can neither raise nor clear it.
- **Fast confirmation.** Because latching needs only a short consecutive run rather than a full sliding window, a genuine sustained temperature rise under load is flagged within a few frames.
- **Loop/version isolation.** Every `(pod_id, loop_id)` owns its own state machine and active calibration version; concurrent rollouts on two loops of the same pod never cross-talk, and loop calibrations never advance the pod baseline or invalidate pod-scoped throttle ledgers.
- **Rollback re-evaluation.** A bounded per-channel ring (default 24 samples) retains raw readings. A publish or rollback resets only the warning latches and replays the retained readings against the new reference, so the next diagnostic read already reflects the recovered calibration.
- **Quality gating.** `PROBE_STUCK`, `MISSING`, and `ZERO_LOAD` readings carry no calibration evidence and never enter a retained ring; dead/quarantined channels are excluded via the same dead-probe assessment as the rest of the pipeline.

## 5. CLI Interface

- `python3 -m liquid_cooling_pue.cli demo`: Executes a representative multi-rack liquid cooling scenario and prints structured JSON.
- `python3 -m liquid_cooling_pue.cli bench [--items N]`: Measures throughput, P95 latency, and peak memory footprint across `N` telemetry frames.
- `python3 -m liquid_cooling_pue.cli fuzz [--seed S]`: Executes randomized edge-case telemetry workloads covering dead probes, unit conversions, ordering permutations, large meter offsets, and extreme outliers.
- `python3 -m liquid_cooling_pue.cli serve [--host H] [--port P]`: Starts the threaded HTTP API server.
