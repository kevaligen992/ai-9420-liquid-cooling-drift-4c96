"""End-to-end HTTP tests for per-loop calibration warning endpoints."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

from liquid_cooling_pue import LiquidCoolingRuntime, RuntimeConfig
from liquid_cooling_pue.server import create_server

MEANS = {"pue": 1.14, "delta_t_c": 8.5, "outlet_temp_c": 34.5}
STDS = {"pue": 0.025, "delta_t_c": 0.9, "outlet_temp_c": 1.5}


class TestCalibrationHttp(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="cal_http_")
        self.runtime = LiquidCoolingRuntime(
            RuntimeConfig.load(data_dir=Path(self._tmp.name))
        )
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

    def _json(
        self, method: str, path: str, body: dict | None = None
    ) -> tuple[int, dict]:
        url = f"http://127.0.0.1:{self.port}{path}"
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    def test_routes_advertise_calibration_endpoints(self) -> None:
        _, routes = self._json("GET", "/routes")
        paths = [r["path"] for r in routes["routes"]]
        self.assertIn("/api/v1/pods/<pod_id>/loops/<loop_id>/calibration", paths)

    def test_publish_get_and_rollback_loop_calibration(self) -> None:
        path = "/api/v1/pods/pod-http/loops/loop-a/calibration"
        code1, b1 = self._json("POST", path, {
            "channel_means": MEANS, "channel_stds": STDS,
        })
        self.assertEqual(code1, 201)
        self.assertEqual(b1["baseline"]["baseline_version"], 1)
        self.assertEqual(b1["calibration_warning"]["warning_level"], "OK")

        code2, b2 = self._json("POST", path, {
            "channel_means": {**MEANS, "pue": 1.22},
            "channel_stds": STDS,
            "expected_version": 1,
        })
        self.assertEqual(code2, 201)
        self.assertEqual(b2["baseline"]["baseline_version"], 2)

        # Optimistic conflict on stale version.
        code_conflict, err = self._json("POST", path, {
            "channel_means": MEANS, "channel_stds": STDS, "expected_version": 1,
        })
        self.assertEqual(code_conflict, 409)
        self.assertEqual(err["error"], "ERR_STALE_VERSION")

        code_get, got = self._json("GET", path)
        self.assertEqual(code_get, 200)
        self.assertEqual(got["baseline_version"], 2)

        code_rb, rb = self._json("POST", path, {
            "rollback_to_version": 1, "expected_version": 2, "reason": "revert",
        })
        self.assertEqual(code_rb, 200)
        self.assertEqual(rb["baseline"]["baseline_version"], 3)
        self.assertAlmostEqual(rb["baseline"]["channel_means"]["pue"], 1.14)

    def test_telemetry_response_carries_loop_warning(self) -> None:
        # Seed a loop calibration first.
        self._json(
            "POST",
            "/api/v1/pods/pod-http/loops/loop-a/calibration",
            {"channel_means": MEANS, "channel_stds": STDS},
        )
        code, out = self._json(
            "POST",
            "/api/v1/pods/pod-http/telemetry",
            {"frames": [{
                "event_id": "http-cal-1",
                "rack_id": "rack-a",
                "loop_id": "loop-a",
                "ts": 100.0,
                "inlet_temp": 26.0,
                "outlet_temp": 34.5,
                "coolant_flow": 62.0,
                "it_power": 36.0,
                "facility_power": 41.04,
            }]},
        )
        self.assertEqual(code, 200)
        self.assertIn("loop-a", out["calibration_warnings"])
        self.assertEqual(
            out["calibration_warnings"]["loop-a"]["warning_level"], "OK"
        )


if __name__ == "__main__":
    unittest.main()
