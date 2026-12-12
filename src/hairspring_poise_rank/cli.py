"""Command-line interface for demo, bench, fault-replay, and serve commands."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Sequence

from hairspring_poise_rank.http_api import create_http_server
from hairspring_poise_rank.pipeline import HairspringPoisePipeline, load_pipeline_config
from hairspring_poise_rank.poise_parity_audit.service import generate_bench_candidates


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for hairspring_poise_rank CLI."""
    parser = argparse.ArgumentParser(
        prog="hairspring_poise_rank",
        description="Mechanical watchmaking poise-screw ranking and micro-batch engine.",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Optional path to JSON configuration file",
    )
    parser.add_argument(
        "--db",
        default=None,
        help="Optional SQLite database file path (defaults to config value)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_cmd = sub.add_parser("demo", help="Run end-to-end horology ranking workshop demo")
    demo_cmd.add_argument("--caliber", default="CAL-3235", help="Watch caliber reference")
    demo_cmd.add_argument("--count", type=int, default=16, help="Candidate poise pairings")

    bench_cmd = sub.add_parser("bench", help="Run O(N) memory and latency benchmark")
    bench_cmd.add_argument("--items", type=int, default=360, help="Total candidate items")
    bench_cmd.add_argument("--batches", type=int, default=12, help="Number of batches")
    bench_cmd.add_argument("--caliber", default="CAL-BENCH", help="Benchmark caliber")

    replay_cmd = sub.add_parser(
        "fault-replay",
        help="Run six-mode parity, retraction, and rollback fencing audit",
    )
    replay_cmd.add_argument("--caliber", default="CAL-3235", help="Watch caliber reference")

    serve_cmd = sub.add_parser("serve", help="Start ThreadingHTTPServer JSON API")
    serve_cmd.add_argument("--host", default="0.0.0.0", help="Bind host")
    serve_cmd.add_argument("--port", type=int, default=8000, help="Bind port")

    return parser


def run_demo(
    pipeline: HairspringPoisePipeline,
    caliber_ref: str = "CAL-3235",
    count: int = 16,
) -> dict[str, Any]:
    """Execute a complete demo workflow: recommend, idempotent replay, retract, parity."""
    candidates = generate_bench_candidates(count=count, caliber_ref=caliber_ref, seed=1523)
    cutoff = candidates[-1].bench_ts
    first = pipeline.recommend_batch(
        raw_candidates=candidates,
        caliber_ref=caliber_ref,
        batch_key="demo-bench-001",
        expected_epoch=0,
        cutoff_ts=cutoff,
        micro_batch_size=4,
    )
    replay = pipeline.recommend_batch(
        raw_candidates=candidates,
        caliber_ref=caliber_ref,
        batch_key="demo-bench-001",
        expected_epoch=0,
        cutoff_ts=cutoff,
        micro_batch_size=2,
    )
    parity = pipeline.run_parity_audit(
        raw_candidates=candidates,
        caliber_ref=caliber_ref,
        cutoff_ts=cutoff,
    )
    return {
        "command": "demo",
        "caliber_ref": caliber_ref,
        "accepted": first["accepted"],
        "epoch": first["epoch"],
        "idempotent_replay_verified": bool(
            replay["idempotent_replay"] and replay["digest"] == first["digest"]
        ),
        "six_mode_parity_equal": parity["all_modes_equal"],
        "top_k": first["top_k"],
        "weights": first["weights"],
        "drift_alert": first["drift_gate"]["drift_alert"],
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning POSIX exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = load_pipeline_config(config_path=args.config, db_path_override=args.db)
    pipeline = HairspringPoisePipeline(cfg)

    try:
        if args.command == "demo":
            result = run_demo(pipeline, caliber_ref=args.caliber, count=args.count)
            print(json.dumps(result, indent=2, ensure_ascii=True))
            return 0

        if args.command == "bench":
            report = pipeline.auditor.run_benchmark(
                items=args.items,
                batches=args.batches,
                caliber_ref=args.caliber,
            )
            print(json.dumps({"command": "bench", **report.to_dict()}, indent=2, ensure_ascii=True))
            return 0

        if args.command == "fault-replay":
            report = pipeline.auditor.run_fault_replay(caliber_ref=args.caliber)
            print(
                json.dumps(
                    {"command": "fault-replay", **report.to_dict()},
                    indent=2,
                    ensure_ascii=True,
                )
            )
            return 0 if report.passed else 1

        if args.command == "serve":
            server = create_http_server(pipeline, host=args.host, port=args.port)
            try:
                print(
                    json.dumps(
                        {
                            "event": "server_started",
                            "host": args.host,
                            "port": args.port,
                            "journal_mode": pipeline.ledger.journal_mode,
                        },
                        ensure_ascii=True,
                    ),
                    flush=True,
                )
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                server.server_close()
            return 0

        parser.print_help(sys.stderr)
        return 2
    finally:
        pipeline.close()
