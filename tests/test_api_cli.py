"""Unit tests for HTTP router dispatch, ephemeral HTTP smoke test, and CLI."""

from __future__ import annotations

import contextlib
import io
import json
import threading
import unittest
from urllib.request import urlopen

from hairspring_poise_rank.cli import main as cli_main
from hairspring_poise_rank.http_api import PoiseApiRouter, create_http_server
from hairspring_poise_rank.pipeline import HairspringPoisePipeline, PipelineConfig
from hairspring_poise_rank.poise_parity_audit import generate_bench_candidates


class TestApiAndCli(unittest.TestCase):
    """Verify HTTP router, socket smoke test, and CLI demo/bench/fault-replay."""

    def setUp(self) -> None:
        self.pipeline = HairspringPoisePipeline(PipelineConfig(db_path=":memory:"))
        self.router = PoiseApiRouter(self.pipeline)

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_healthz_and_routes_dispatch(self) -> None:
        status, health = self.router.dispatch("GET", "/healthz")
        self.assertEqual(status, 200)
        self.assertEqual(health["status"], "ok")

        status_r, routes_body = self.router.dispatch("GET", "/routes")
        self.assertEqual(status_r, 200)
        paths = {r["path"] for r in routes_body["routes"]}
        self.assertIn("/api/v1/poise/recommend", paths)
        self.assertIn("/api/v1/poise/ledger", paths)
        self.assertIn("/api/v1/poise/rollback", paths)
        self.assertIn("/api/v1/poise/parity", paths)

    def test_recommend_idempotent_conflict_and_ledger_dispatch(self) -> None:
        cands = [c.to_dict() for c in generate_bench_candidates(count=8, caliber_ref="CAL-API")]
        s1, body1 = self.router.dispatch(
            "POST",
            "/api/v1/poise/recommend",
            body={"caliber_ref": "CAL-API", "batch_key": "api-b1", "expected_epoch": 0, "candidates": cands},
        )
        self.assertEqual(s1, 200)
        self.assertEqual(body1["epoch"], 1)
        self.assertFalse(body1["idempotent_replay"])

        s_rep, body_rep = self.router.dispatch(
            "POST",
            "/api/v1/poise/recommend",
            body={"caliber_ref": "CAL-API", "batch_key": "api-b1", "expected_epoch": 0, "candidates": cands},
        )
        self.assertEqual(s_rep, 200)
        self.assertTrue(body_rep["idempotent_replay"])

        s_conf, _ = self.router.dispatch(
            "POST",
            "/api/v1/poise/recommend",
            body={"caliber_ref": "CAL-API", "batch_key": "api-b1", "candidates": cands[:3]},
        )
        self.assertEqual(s_conf, 409)

        s_led, ledger = self.router.dispatch("GET", "/api/v1/poise/ledger?caliber_ref=CAL-API")
        self.assertEqual(s_led, 200)
        self.assertEqual(ledger["epoch_state"]["current_epoch"], 1)

    def test_rollback_and_parity_endpoints(self) -> None:
        cands = [c.to_dict() for c in generate_bench_candidates(count=8, caliber_ref="CAL-RB")]
        self.router.dispatch(
            "POST",
            "/api/v1/poise/recommend",
            body={"caliber_ref": "CAL-RB", "batch_key": "rb-1", "candidates": cands},
        )
        s_rb, rb_body = self.router.dispatch(
            "POST",
            "/api/v1/poise/rollback",
            body={"caliber_ref": "CAL-RB", "target_epoch": 0},
        )
        self.assertEqual(s_rb, 200)
        self.assertEqual(rb_body["target_epoch"], 0)
        self.assertEqual(rb_body["rolled_back_commits"], 1)

        s_par, par_body = self.router.dispatch(
            "POST",
            "/api/v1/poise/parity",
            body={"caliber_ref": "CAL-RB", "candidates": cands},
        )
        self.assertEqual(s_par, 200)
        self.assertTrue(par_body["all_modes_equal"])

    def test_bad_request_and_not_found_handling(self) -> None:
        s400, _ = self.router.dispatch("POST", "/api/v1/poise/recommend", body={"candidates": "bad"})
        self.assertEqual(s400, 400)
        s404, _ = self.router.dispatch("GET", "/api/v1/unknown")
        self.assertEqual(s404, 404)

    def test_ephemeral_port_http_server_smoke(self) -> None:
        server = create_http_server(self.pipeline, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_cli_demo_bench_and_fault_replay(self) -> None:
        for args, key in [
            (["demo", "--count", "10"], "six_mode_parity_equal"),
            (["bench", "--items", "60", "--batches", "3"], "throughput_items_per_sec"),
            (["fault-replay"], "passed"),
        ]:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(args)
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertIn(key, parsed)
            if isinstance(parsed[key], bool):
                self.assertTrue(parsed[key])


if __name__ == "__main__":
    unittest.main()
