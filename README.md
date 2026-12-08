> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Liquid Cooling PUE Anomaly Detection & Dead-Probe Estimation Service

大型数据中心液冷能效异常检测与零方差死传感器稳健估计服务（`liquid_cooling_pue`）。

## Overview

High-density AI compute pods rely on direct-to-chip liquid cooling distribution units (CDUs). Telemetry arriving from rack manifolds mixes heterogeneous units (`°C`/`K`, `L/min`/`m³/h`, `kW`/`W`), arrives out of order across network hops, carries huge cumulative utility meter offsets, and frequently contains stuck probes reporting flatline constants alongside legitimate zero-load maintenance intervals.

`liquid_cooling_pue` provides a zero-dependency Python 3.11 standard-library service that ingests rack/CDU telemetry, isolates dead probes without masking genuine thermal runaway, tracks streaming efficiency drift, and issues version-checked power-cap commands (`NOMINAL`, `ADVISORY`, `THROTTLE_RACK`, `ISOLATE_CDU`) backed by SQLite WAL persistence.

## Package Architecture

- `liquid_cooling_pue.rack_telemetry`: Bounded out-of-order ingestion, unit normalization (`C`/`K`, `L/min`/`m3/h`, `kW`/`W`), deduplication, and tri-state missingness (`MISSING` / `ZERO_LOAD` / `PROBE_STUCK`).
- `liquid_cooling_pue.delta_moments`: Single-pass streaming moment estimator supporting parallel chunk merges and huge baseline energy counter offsets.
- `liquid_cooling_pue.sensor_norm`: Per-pod and per-coolant-loop normalization isolated by active baseline version.
- `liquid_cooling_pue.dead_probe_guard`: Stuck/flatline probe detector, channel quarantine manager, and redundant-loop fallback estimator.
- `liquid_cooling_pue.anomaly_scorer`: Bounded anomaly probability and out-of-distribution scorer separating genuine PUE degradation from inlet ambient shifts.
- `liquid_cooling_pue.cooling_drift`: Sliding-window distribution drift monitor handling sparse bins and steady-state nocturnal load windows.
- `liquid_cooling_pue.calibration_guard`: Per-coolant-loop recalibration warning guard. Spike-robust streak latching (a lone spike can neither raise nor clear a warning), fast confirmation of sustained under-load drift, per-loop calibration-version isolation, and immediate re-scoring of retained readings after a calibration rollback.
- `liquid_cooling_pue.cap_controller`: Version-pinned rack power-cap and CDU throttling arbiter with hysteresis and idempotent decision keys.
- `liquid_cooling_pue.dc_state_db`: SQLite WAL persistence for versioned cooling baselines, loop-scoped calibrations, dead-probe blocklists, optimistic concurrency locks, idempotent throttle ledgers, and rollback audit logs.

## Quick Start

```bash
# Run unit tests
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# Run end-to-end demonstration
PYTHONPATH=src python3 -m liquid_cooling_pue.cli demo

# Run latency and memory benchmark
PYTHONPATH=src python3 -m liquid_cooling_pue.cli bench --items 1500

# Run adversarial workload fuzz check
PYTHONPATH=src python3 -m liquid_cooling_pue.cli fuzz --seed 42

# Launch HTTP API server
PYTHONPATH=src python3 -m liquid_cooling_pue.cli serve --host 0.0.0.0 --port 8000
```

## HTTP API Endpoints

- `GET /healthz`: Liveness and database status check.
- `GET /routes`: Machine-readable route catalog.
- `POST /api/v1/pods/<pod_id>/telemetry`: Ingest one or more rack/CDU telemetry frames and evaluate thermal/PUE actions.
- `GET /api/v1/pods/<pod_id>/diagnostics`: Retrieve current pod moments, drift status, anomaly score, and active power-cap state.
- `GET /api/v1/pods/<pod_id>/dead-probes`: List quarantined dead probes for a pod and support probe replacement synchronization.
- `POST /api/v1/cooling-baselines`: Publish or roll back a versioned cooling baseline with optimistic version checks.
- `GET /api/v1/pods/<pod_id>/loops/<loop_id>/calibration`: Read the per-loop recalibration warning against that loop's active calibration version.
- `POST /api/v1/pods/<pod_id>/loops/<loop_id>/calibration`: Publish or roll back a loop-scoped calibration with per-loop optimistic version checks; retained readings are re-scored immediately.

## Container Deployment

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:18319/healthz
```
