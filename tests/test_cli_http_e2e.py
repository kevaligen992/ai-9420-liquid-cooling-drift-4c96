"""End-to-end tests for cross-module propagation, CLI workflows, and live HTTP server."""

from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request

from liquid_cooling_pue import LiquidCoolingRuntime, RuntimeConfig
from liquid_cooling_pue.cli import main as cli_main
from liquid_cooling_pue.server import create_server


class TestCliHttpE2E(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="lc_e2e_")
        self.runtime = LiquidCoolingRuntime(RuntimeConfig.load(data_dir=Path(self._tmp.name)))
        self.server = create_server(self.runtime, host="127.0.0.1", port=0)
        self.port = self.server.server_address[1]
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=3.0)
        self.runtime.close()
        self._tmp.cleanup()

    def _http_json(
        self,
        method: str,
        path: str,
        body: dict[str, object] | None = None,
    ) -> tuple[int, dict[str, object]]:
        url = f"http://127.0.0.1:{self.port}{path}"
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    def test_cross_module_version_propagation_on_replace_and_rollback(self) -> None:
        self.runtime.publish_baseline(
            pod_id="pod-sync",
            loop_id="loop-1",
            channel_means={
                "inlet_temp_c": 26.0,
                "outlet_temp_c": 34.5,
                "delta_t_c": 8.5,
                "coolant_flow_lpm": 62.0,
                "it_power_kw": 36.0,
                "facility_power_kw": 41.04,
                "pue": 1.14,
            },
            channel_stds={
                "inlet_temp_c": 1.2,
                "outlet_temp_c": 1.5,
                "delta_t_c": 0.9,
                "coolant_flow_lpm": 3.5,
                "it_power_kw": 4.0,
                "facility_power_kw": 4.6,
                "pue": 0.025,
            },
        )
        # Ingest frame with dead probe + runaway -> persists active throttle decision at v1.
        self.runtime.ingest_telemetry(
            "pod-sync",
            [
                {
                    "event_id": "sync-e1",
                    "rack_id": "rack-1",
                    "loop_id": "loop-1",
                    "ts": 1000.0,
                    "inlet_temp": 26.0,
                    "outlet_temp": 50.2,
                    "coolant_flow": 60.0,
                    "it_power": 38.0,
                    "facility_power": 54.0,
                    "probe_flags": {"coolant_flow_lpm": "STUCK"},
                }
            ],
        )
        diag_v1 = self.runtime.get_pod_diagnostics("pod-sync")
        self.assertEqual(diag_v1["baseline_version"], 1)
        self.assertEqual(
            diag_v1["module_versions"],
            {"dead_probe_guard": 1, "sensor_norm": 1, "cooling_drift": 1, "cap_controller": 1},
        )
        self.assertEqual(diag_v1["active_throttle_count"], 1)

        # Replacing dead probe bumps version to v2 across all 4 modules and invalidates v1 decision.
        rep = self.runtime.replace_dead_probe(
            pod_id="pod-sync",
            rack_id="rack-1",
            channel="coolant_flow_lpm",
            expected_version=1,
        )
        self.assertEqual(rep["baseline"]["baseline_version"], 2)
        self.assertEqual(rep["invalidated_decisions"], 1)
        diag_v2 = self.runtime.get_pod_diagnostics("pod-sync")
        self.assertEqual(
            diag_v2["module_versions"],
            {"dead_probe_guard": 2, "sensor_norm": 2, "cooling_drift": 2, "cap_controller": 2},
        )
        self.assertEqual(diag_v2["active_throttle_count"], 0)

        # Rollback to v1 creates monotonic v3 across all modules and logs rollback audit.
        rb = self.runtime.rollback_baseline(
            pod_id="pod-sync",
            target_version=1,
            expected_version=2,
            reason="restore_reference",
        )
        self.assertEqual(rb["baseline"]["baseline_version"], 3)
        diag_v3 = self.runtime.get_pod_diagnostics("pod-sync")
        self.assertEqual(
            diag_v3["module_versions"],
            {"dead_probe_guard": 3, "sensor_norm": 3, "cooling_drift": 3, "cap_controller": 3},
        )
        self.assertEqual(diag_v3["rollback_audit_count"], 1)

    def test_cli_demo_returns_valid_json(self) -> None:
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            code = cli_main(["demo"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["rollback"]["baseline"]["baseline_version"], 3)

    def test_cli_bench_measures_latency_and_memory(self) -> None:
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            code = cli_main(["bench", "--items", "250"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["metrics"]["items_processed"], 250)
        self.assertGreater(payload["metrics"]["throughput_per_sec"], 0.0)
        self.assertGreater(payload["metrics"]["peak_memory_bytes"], 0)

    def test_cli_fuzz_passes_all_invariants(self) -> None:
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            code = cli_main(["fuzz", "--seed", "42"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["all_passed"])
        self.assertGreaterEqual(payload["total_quarantines"], 1)
        self.assertGreaterEqual(payload["total_duplicates_filtered"], 4)

    def test_http_healthz_and_routes(self) -> None:
        code_h, health = self._http_json("GET", "/healthz")
        self.assertEqual(code_h, 200)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["journal_mode"], "wal")

        code_r, routes = self._http_json("GET", "/routes")
        self.assertEqual(code_r, 200)
        paths = [r["path"] for r in routes["routes"]]  # type: ignore[index]
        self.assertIn("/api/v1/pods/<pod_id>/telemetry", paths)
        self.assertIn("/api/v1/cooling-baselines", paths)

    def test_http_telemetry_diagnostics_and_dead_probes_lifecycle(self) -> None:
        code_t, tel = self._http_json(
            "POST",
            "/api/v1/pods/pod-http/telemetry",
            {
                "frames": [
                    {
                        "event_id": "http-1",
                        "rack_id": "rack-a",
                        "loop_id": "loop-h",
                        "ts": 100.0,
                        "inlet_temp": 299.15,
                        "outlet_temp": 307.65,
                        "temp_unit": "K",
                        "coolant_flow": 3.72,
                        "flow_unit": "m3/h",
                        "it_power": 36000.0,
                        "facility_power": 41040.0,
                        "power_unit": "W",
                    },
                    {
                        "event_id": "http-2",
                        "rack_id": "rack-a",
                        "loop_id": "loop-h",
                        "ts": 105.0,
                        "inlet_temp": 26.0,
                        "outlet_temp": 49.5,
                        "coolant_flow": 60.0,
                        "it_power": 38.0,
                        "facility_power": 52.0,
                        "probe_flags": {"coolant_flow_lpm": "STUCK"},
                    },
                ]
            },
        )
        self.assertEqual(code_t, 200)
        self.assertEqual(tel["accepted_count"], 2)

        code_d, diag = self._http_json("GET", "/api/v1/pods/pod-http/diagnostics")
        self.assertEqual(code_d, 200)
        self.assertEqual(diag["pod_id"], "pod-http")
        self.assertEqual(diag["baseline_version"], 1)

        code_p, dead = self._http_json("GET", "/api/v1/pods/pod-http/dead-probes")
        self.assertEqual(code_p, 200)
        self.assertEqual(dead["quarantined_count"], 1)

    def test_http_cooling_baselines_optimistic_conflict_and_rollback(self) -> None:
        code1, b1 = self._http_json(
            "POST",
            "/api/v1/cooling-baselines",
            {
                "pod_id": "pod-base",
                "loop_id": "loop-b",
                "channel_means": {"pue": 1.14, "delta_t_c": 8.5},
                "channel_stds": {"pue": 0.02, "delta_t_c": 0.8},
            },
        )
        self.assertEqual(code1, 201)
        self.assertEqual(b1["baseline"]["baseline_version"], 1)  # type: ignore[index]

        code2, b2 = self._http_json(
            "POST",
            "/api/v1/cooling-baselines",
            {
                "pod_id": "pod-base",
                "loop_id": "loop-b",
                "channel_means": {"pue": 1.18, "delta_t_c": 9.2},
                "channel_stds": {"pue": 0.03, "delta_t_c": 1.0},
                "expected_version": 1,
            },
        )
        self.assertEqual(code2, 201)
        self.assertEqual(b2["baseline"]["baseline_version"], 2)  # type: ignore[index]

        code_conflict, err = self._http_json(
            "POST",
            "/api/v1/cooling-baselines",
            {
                "pod_id": "pod-base",
                "loop_id": "loop-b",
                "channel_means": {"pue": 1.20},
                "channel_stds": {"pue": 0.03},
                "expected_version": 1,
            },
        )
        self.assertEqual(code_conflict, 409)
        self.assertEqual(err["error"], "ERR_STALE_VERSION")

        code_rb, rb = self._http_json(
            "POST",
            "/api/v1/cooling-baselines",
            {
                "pod_id": "pod-base",
                "rollback_to_version": 1,
                "expected_version": 2,
                "reason": "revert_shift",
            },
        )
        self.assertEqual(code_rb, 200)
        self.assertEqual(rb["baseline"]["baseline_version"], 3)  # type: ignore[index]


if __name__ == "__main__":
    unittest.main()
