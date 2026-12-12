"""HTTP JSON API server and direct in-process request router."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from hairspring_poise_rank.beat_error_gate.contracts import PolicyEpochError
from hairspring_poise_rank.caliber_wal_db.contracts import (
    BatchConflictError,
    EpochConflictError,
)
from hairspring_poise_rank.pipeline import HairspringPoisePipeline
from hairspring_poise_rank.poise_parity_audit.service import generate_bench_candidates
from hairspring_poise_rank.poise_rank_accum.contracts import StaleEpochError

ROUTE_TABLE: list[dict[str, str]] = [
    {"method": "GET", "path": "/healthz", "summary": "Liveness and WAL journal status"},
    {"method": "GET", "path": "/routes", "summary": "List available HTTP API routes"},
    {
        "method": "POST",
        "path": "/api/v1/poise/recommend",
        "summary": "Submit poise candidates for Top-K ranking and weight update",
    },
    {
        "method": "GET",
        "path": "/api/v1/poise/ledger",
        "summary": "Query caliber epoch state, commits, and retractions",
    },
    {
        "method": "POST",
        "path": "/api/v1/poise/rollback",
        "summary": "Roll back caliber epoch and fence downstream state",
    },
    {
        "method": "POST",
        "path": "/api/v1/poise/parity",
        "summary": "Run six-mode execution parity audit anchored at in-use weights",
    },
    {
        "method": "POST",
        "path": "/api/v1/poise/recompute",
        "summary": "Read-only live-weight recompute; verify batched results match full batch",
    },
    {
        "method": "POST",
        "path": "/api/v1/poise/release-verdict",
        "summary": "Rule whether a historical commit receipt may still gate assembly release",
    },
]


class PoiseApiRouter:
    """Socket-free JSON request dispatcher for unit tests and HTTP handler."""

    def __init__(self, pipeline: HairspringPoisePipeline) -> None:
        self._pipeline = pipeline

    @property
    def pipeline(self) -> HairspringPoisePipeline:
        """Return backing orchestration pipeline."""
        return self._pipeline

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Dispatch an HTTP method/path/body tuple to (status_code, json_dict)."""
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        payload = body if isinstance(body, dict) else {}

        try:
            if method == "GET" and path == "/healthz":
                return HTTPStatus.OK.value, self._pipeline.health_status()

            if method == "GET" and path == "/routes":
                return HTTPStatus.OK.value, {"routes": ROUTE_TABLE}

            if method == "GET" and path == "/api/v1/poise/ledger":
                caliber = query.get("caliber_ref", ["CAL-3235"])[0]
                return HTTPStatus.OK.value, self._pipeline.inspect_ledger(caliber)

            if method == "POST" and path == "/api/v1/poise/recommend":
                caliber = str(payload.get("caliber_ref", "CAL-3235"))
                candidates = payload.get("candidates")
                if not isinstance(candidates, list):
                    return HTTPStatus.BAD_REQUEST.value, {
                        "error": "Field 'candidates' must be a list"
                    }
                result = self._pipeline.recommend_batch(
                    raw_candidates=candidates,
                    caliber_ref=caliber,
                    batch_key=payload.get("batch_key"),
                    expected_epoch=payload.get("expected_epoch"),
                    cutoff_ts=payload.get("cutoff_ts"),
                    micro_batch_size=int(payload.get("micro_batch_size", 4)),
                    top_k=payload.get("top_k"),
                )
                return HTTPStatus.OK.value, result

            if method == "POST" and path == "/api/v1/poise/rollback":
                caliber = str(payload.get("caliber_ref", "CAL-3235"))
                if "target_epoch" not in payload:
                    return HTTPStatus.BAD_REQUEST.value, {
                        "error": "Field 'target_epoch' is required"
                    }
                target_epoch = int(payload["target_epoch"])
                result = self._pipeline.rollback_caliber(caliber, target_epoch)
                return HTTPStatus.OK.value, result

            if method == "POST" and path == "/api/v1/poise/parity":
                caliber = str(payload.get("caliber_ref", "CAL-3235"))
                raw_cands = payload.get("candidates")
                if raw_cands is None:
                    raw_cands = generate_bench_candidates(count=12, caliber_ref=caliber)
                elif not isinstance(raw_cands, list):
                    return HTTPStatus.BAD_REQUEST.value, {
                        "error": "Field 'candidates' must be a list when provided"
                    }
                report = self._pipeline.run_parity_audit(
                    raw_cands,
                    caliber_ref=caliber,
                    cutoff_ts=payload.get("cutoff_ts"),
                )
                return HTTPStatus.OK.value, report

            if method == "POST" and path == "/api/v1/poise/recompute":
                caliber = str(payload.get("caliber_ref", "CAL-3235"))
                raw_cands = payload.get("candidates")
                if not isinstance(raw_cands, list):
                    return HTTPStatus.BAD_REQUEST.value, {
                        "error": "Field 'candidates' must be a list"
                    }
                report = self._pipeline.recompute_readonly(
                    raw_cands,
                    caliber_ref=caliber,
                    cutoff_ts=payload.get("cutoff_ts"),
                    micro_batch_size=int(payload.get("micro_batch_size", 4)),
                    top_k=payload.get("top_k"),
                    include_persistent_history=bool(
                        payload.get("include_persistent_history", True)
                    ),
                )
                return HTTPStatus.OK.value, report

            if method == "POST" and path == "/api/v1/poise/release-verdict":
                caliber = str(payload.get("caliber_ref", "CAL-3235"))
                batch_key = payload.get("batch_key")
                if not batch_key:
                    return HTTPStatus.BAD_REQUEST.value, {
                        "error": "Field 'batch_key' is required"
                    }
                verdict = self._pipeline.rule_on_assembly_release(
                    caliber_ref=caliber,
                    batch_key=str(batch_key),
                )
                return HTTPStatus.OK.value, verdict

            return HTTPStatus.NOT_FOUND.value, {"error": f"Unknown route {method} {path}"}

        except (BatchConflictError, EpochConflictError, StaleEpochError, PolicyEpochError) as exc:
            return HTTPStatus.CONFLICT.value, {"error": str(exc)}
        except (ValueError, TypeError, KeyError) as exc:
            return HTTPStatus.BAD_REQUEST.value, {"error": str(exc)}


def make_handler(router: PoiseApiRouter) -> type[BaseHTTPRequestHandler]:
    """Create a ThreadingHTTPServer handler class bound to a PoiseApiRouter."""

    class PoiseRequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, data: dict[str, Any]) -> None:
            raw = json.dumps(data, ensure_ascii=True).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> tuple[dict[str, Any] | None, str | None]:
            length_str = self.headers.get("Content-Length", "0")
            try:
                length = int(length_str)
            except ValueError:
                return None, "Invalid Content-Length header"
            if length <= 0:
                return {}, None
            raw = self.rfile.read(length)
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                return None, f"Invalid JSON payload: {exc}"
            if not isinstance(parsed, dict):
                return None, "JSON request body must be an object"
            return parsed, None

        def do_GET(self) -> None:
            status, payload = router.dispatch("GET", self.path)
            self._send_json(status, payload)

        def do_POST(self) -> None:
            body, err = self._read_json_body()
            if err is not None:
                self._send_json(HTTPStatus.BAD_REQUEST.value, {"error": err})
                return
            status, payload = router.dispatch("POST", self.path, body=body)
            self._send_json(status, payload)

        def log_message(self, format: str, *args: object) -> None:
            return

    return PoiseRequestHandler


def create_http_server(
    pipeline: HairspringPoisePipeline,
    host: str = "0.0.0.0",
    port: int = 8000,
) -> ThreadingHTTPServer:
    """Instantiate a ThreadingHTTPServer wired to the given pipeline."""
    router = PoiseApiRouter(pipeline)
    handler_cls = make_handler(router)
    return ThreadingHTTPServer((host, port), handler_cls)
