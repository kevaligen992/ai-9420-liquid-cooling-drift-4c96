"""Stdlib ThreadingHTTPServer exposing liquid-cooling PUE diagnostic and control APIs."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
from typing import Any
from urllib.parse import parse_qs, urlparse

from .cap_controller import ControllerError
from .dc_state_db import StateDbError, StateDbErrorCode
from .rack_telemetry import TelemetryError
from .runtime import LiquidCoolingRuntime

POD_TELEMETRY_RE = re.compile(r"^/api/v1/pods/([^/]+)/telemetry$")
POD_DIAGNOSTICS_RE = re.compile(r"^/api/v1/pods/([^/]+)/diagnostics$")
POD_DEAD_PROBES_RE = re.compile(r"^/api/v1/pods/([^/]+)/dead-probes$")
LOOP_CALIBRATION_RE = re.compile(
    r"^/api/v1/pods/([^/]+)/loops/([^/]+)/calibration$"
)

ROUTE_CATALOG: list[dict[str, str]] = [
    {"method": "GET", "path": "/healthz", "description": "Service liveness and SQLite WAL status"},
    {"method": "GET", "path": "/routes", "description": "List available API routes"},
    {
        "method": "POST",
        "path": "/api/v1/pods/<pod_id>/telemetry",
        "description": "Ingest rack/CDU telemetry frames and evaluate power-cap directives",
    },
    {
        "method": "GET",
        "path": "/api/v1/pods/<pod_id>/diagnostics",
        "description": "Fetch streaming moments, drift, anomaly score, and active power-cap state",
    },
    {
        "method": "GET",
        "path": "/api/v1/pods/<pod_id>/dead-probes",
        "description": "List quarantined dead probes and fallback estimates for a pod",
    },
    {
        "method": "POST",
        "path": "/api/v1/pods/<pod_id>/dead-probes",
        "description": "Record probe replacement and propagate bumped baseline version",
    },
    {
        "method": "POST",
        "path": "/api/v1/cooling-baselines",
        "description": "Publish or roll back a versioned cooling baseline with optimistic locking",
    },
    {
        "method": "GET",
        "path": "/api/v1/pods/<pod_id>/loops/<loop_id>/calibration",
        "description": "Read the per-loop recalibration warning against the loop's active calibration",
    },
    {
        "method": "POST",
        "path": "/api/v1/pods/<pod_id>/loops/<loop_id>/calibration",
        "description": "Publish or roll back a loop-scoped calibration version with optimistic locking",
    },
]


class LiquidCoolingHTTPServer(ThreadingHTTPServer):
    """Threaded HTTP server carrying a shared LiquidCoolingRuntime instance."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        runtime: LiquidCoolingRuntime,
    ) -> None:
        self.runtime = runtime
        super().__init__(server_address, LiquidCoolingRequestHandler)


class LiquidCoolingRequestHandler(BaseHTTPRequestHandler):
    """JSON HTTP request handler for liquid cooling endpoints."""

    server: LiquidCoolingHTTPServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length_hdr = self.headers.get("Content-Length")
        if not length_hdr:
            return {}
        try:
            length = int(length_hdr)
        except ValueError as exc:
            raise ValueError("invalid Content-Length header") from exc
        raw = self.rfile.read(max(0, length))
        if not raw:
            return {}
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("request body must be a JSON object")
        return parsed

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)

        if path == "/healthz":
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "service": "liquid-cooling-pue",
                    "journal_mode": self.server.runtime.store.journal_mode(),
                },
            )
            return

        if path == "/routes":
            self._send_json(HTTPStatus.OK, {"routes": ROUTE_CATALOG})
            return

        match_diag = POD_DIAGNOSTICS_RE.match(path)
        if match_diag:
            pod_id = match_diag.group(1)
            self._send_json(HTTPStatus.OK, self.server.runtime.get_pod_diagnostics(pod_id))
            return

        match_dead = POD_DEAD_PROBES_RE.match(path)
        if match_dead:
            pod_id = match_dead.group(1)
            active_only = query.get("active_only", ["true"])[0].lower() != "false"
            self._send_json(
                HTTPStatus.OK,
                self.server.runtime.get_pod_dead_probes(pod_id, active_only=active_only),
            )
            return

        match_loop = LOOP_CALIBRATION_RE.match(path)
        if match_loop:
            pod_id = match_loop.group(1)
            loop_id = match_loop.group(2)
            self._send_json(
                HTTPStatus.OK,
                self.server.runtime.get_loop_calibration_warning(pod_id, loop_id),
            )
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "route_not_found", "path": path})

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            body = self._read_json_body()
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "ERR_INVALID_JSON", "message": str(exc)},
            )
            return

        try:
            match_tel = POD_TELEMETRY_RE.match(path)
            if match_tel:
                pod_id = match_tel.group(1)
                frames = body.get("frames") if "frames" in body else [body]
                if not isinstance(frames, list) or not frames:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "ERR_INVALID_FRAME", "message": "frames must be a non-empty list"},
                    )
                    return
                flush = bool(body.get("flush", True))
                res = self.server.runtime.ingest_telemetry(pod_id, frames, flush=flush)
                self._send_json(HTTPStatus.OK, res)
                return

            match_dead = POD_DEAD_PROBES_RE.match(path)
            if match_dead:
                pod_id = match_dead.group(1)
                rack_id = str(body.get("rack_id", ""))
                channel = str(body.get("channel", ""))
                if not rack_id or not channel:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "ERR_INVALID_PAYLOAD", "message": "rack_id and channel are required"},
                    )
                    return
                exp = body.get("expected_version")
                res = self.server.runtime.replace_dead_probe(
                    pod_id=pod_id,
                    rack_id=rack_id,
                    channel=channel,
                    operator=str(body.get("operator", "field-tech")),
                    expected_version=int(exp) if exp is not None else None,
                )
                self._send_json(HTTPStatus.OK, res)
                return

            match_loop_cal = LOOP_CALIBRATION_RE.match(path)
            if match_loop_cal:
                pod_id = match_loop_cal.group(1)
                loop_id = match_loop_cal.group(2)
                if "rollback_to_version" in body:
                    if "expected_version" not in body:
                        self._send_json(
                            HTTPStatus.BAD_REQUEST,
                            {"error": "ERR_INVALID_PAYLOAD", "message": "expected_version is required"},
                        )
                        return
                    res = self.server.runtime.rollback_loop_calibration(
                        pod_id=pod_id,
                        loop_id=loop_id,
                        target_version=int(body["rollback_to_version"]),
                        expected_version=int(body["expected_version"]),
                        operator=str(body.get("operator", "thermal-ops")),
                        reason=str(body.get("reason", "api_rollback")),
                    )
                    self._send_json(HTTPStatus.OK, res)
                    return

                means = body.get("channel_means")
                stds = body.get("channel_stds")
                if not isinstance(means, dict) or not isinstance(stds, dict):
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {
                            "error": "ERR_INVALID_PAYLOAD",
                            "message": "channel_means and channel_stds objects are required",
                        },
                    )
                    return
                exp = body.get("expected_version")
                res = self.server.runtime.publish_loop_calibration(
                    pod_id=pod_id,
                    loop_id=loop_id,
                    channel_means=means,
                    channel_stds=stds,
                    operator=str(body.get("operator", "thermal-ops")),
                    expected_version=int(exp) if exp is not None else None,
                )
                self._send_json(HTTPStatus.CREATED, res)
                return

            if path == "/api/v1/cooling-baselines":
                pod_id = str(body.get("pod_id", ""))
                if not pod_id:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "ERR_INVALID_PAYLOAD", "message": "pod_id is required"},
                    )
                    return
                if "rollback_to_version" in body:
                    if "expected_version" not in body:
                        self._send_json(
                            HTTPStatus.BAD_REQUEST,
                            {"error": "ERR_INVALID_PAYLOAD", "message": "expected_version is required"},
                        )
                        return
                    res = self.server.runtime.rollback_baseline(
                        pod_id=pod_id,
                        target_version=int(body["rollback_to_version"]),
                        expected_version=int(body["expected_version"]),
                        operator=str(body.get("operator", "thermal-ops")),
                        reason=str(body.get("reason", "api_rollback")),
                    )
                    self._send_json(HTTPStatus.OK, res)
                    return

                means = body.get("channel_means")
                stds = body.get("channel_stds")
                if not isinstance(means, dict) or not isinstance(stds, dict):
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {
                            "error": "ERR_INVALID_PAYLOAD",
                            "message": "channel_means and channel_stds objects are required",
                        },
                    )
                    return
                exp = body.get("expected_version")
                res = self.server.runtime.publish_baseline(
                    pod_id=pod_id,
                    loop_id=str(body.get("loop_id", "default-loop")),
                    channel_means=means,
                    channel_stds=stds,
                    operator=str(body.get("operator", "thermal-ops")),
                    expected_version=int(exp) if exp is not None else None,
                )
                self._send_json(HTTPStatus.CREATED, res)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "route_not_found", "path": path})
        except TelemetryError as exc:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": exc.code.value, "message": exc.message},
            )
        except StateDbError as exc:
            status = (
                HTTPStatus.CONFLICT
                if exc.code is StateDbErrorCode.ERR_STALE_VERSION
                else HTTPStatus.BAD_REQUEST
            )
            self._send_json(status, {"error": exc.code.value, "message": exc.message})
        except ControllerError as exc:
            self._send_json(
                HTTPStatus.CONFLICT,
                {"error": exc.code.value, "message": exc.message},
            )


def create_server(
    runtime: LiquidCoolingRuntime,
    host: str = "0.0.0.0",
    port: int = 8000,
) -> LiquidCoolingHTTPServer:
    """Create a configured ThreadingHTTPServer instance."""
    return LiquidCoolingHTTPServer((host, port), runtime)
