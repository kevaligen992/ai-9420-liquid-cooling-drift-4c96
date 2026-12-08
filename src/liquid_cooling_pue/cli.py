"""Command-line interface for demo, bench, fuzz, and HTTP server workflows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
from typing import Callable, Sequence

from .runtime import LiquidCoolingRuntime, RuntimeConfig
from .server import create_server


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="liquid-cooling-pue",
        description="Data-center liquid cooling PUE anomaly detection and dead-probe guard CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run end-to-end liquid cooling demo scenario")
    p_demo.add_argument("--data-dir", type=str, default=None, help="Writable state directory")

    p_bench = sub.add_parser("bench", help="Run scaled throughput, latency, and memory benchmark")
    p_bench.add_argument("--items", type=int, default=1500, help="Number of telemetry frames")
    p_bench.add_argument("--data-dir", type=str, default=None, help="Writable state directory")

    p_fuzz = sub.add_parser("fuzz", help="Run adversarial numerical and state invariant fuzz suite")
    p_fuzz.add_argument("--seed", type=int, default=42, help="Deterministic PRNG seed")
    p_fuzz.add_argument("--data-dir", type=str, default=None, help="Writable state directory")

    p_serve = sub.add_parser("serve", help="Start HTTP API server")
    p_serve.add_argument("--host", type=str, default="0.0.0.0", help="Bind host")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind port")
    p_serve.add_argument("--data-dir", type=str, default=None, help="Writable state directory")

    return parser


def _run_ephemeral_command(
    data_dir: str | None,
    runner: Callable[[LiquidCoolingRuntime], dict[str, object]],
) -> dict[str, object]:
    if data_dir is not None:
        rt = LiquidCoolingRuntime(RuntimeConfig.load(data_dir=Path(data_dir)))
        try:
            return runner(rt)
        finally:
            rt.close()
    with tempfile.TemporaryDirectory(prefix="liquid_cooling_cli_") as tmp_dir:
        rt = LiquidCoolingRuntime(RuntimeConfig.load(data_dir=Path(tmp_dir)))
        try:
            return runner(rt)
        finally:
            rt.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        out = _run_ephemeral_command(args.data_dir, lambda rt: rt.run_demo())
        print(json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True))
        return 0

    if args.command == "bench":
        out = _run_ephemeral_command(args.data_dir, lambda rt: rt.run_bench(items=args.items))
        print(json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True))
        return 0

    if args.command == "fuzz":
        out = _run_ephemeral_command(args.data_dir, lambda rt: rt.run_fuzz(seed=args.seed))
        print(json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True))
        return 0 if out.get("all_passed") else 1

    if args.command == "serve":
        cfg = RuntimeConfig.load(data_dir=args.data_dir)
        runtime = LiquidCoolingRuntime(cfg)
        server = create_server(runtime, host=args.host, port=args.port)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            runtime.close()
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
