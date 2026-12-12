"""Unit tests for live-weight read-only recompute and assembly release rulings."""

from __future__ import annotations

import threading
import unittest

from hairspring_poise_rank.http_api import PoiseApiRouter
from hairspring_poise_rank.pipeline import HairspringPoisePipeline, PipelineConfig
from hairspring_poise_rank.poise_parity_audit import (
    PoiseParityAuditService,
    generate_bench_candidates,
)
from hairspring_poise_rank.poise_parity_audit.service import generate_bench_candidates as gen_cands


def _commit_three_batches(pipe: HairspringPoisePipeline, caliber: str = "CAL-RC") -> list:
    batches = []
    for i in range(3):
        raw = [
            c.to_dict()
            for c in generate_bench_candidates(count=12, caliber_ref=caliber, seed=100 + i)
        ]
        pipe.recommend_batch(raw, caliber_ref=caliber, batch_key=f"b{i}", expected_epoch=i)
        batches.append(raw)
    return batches


class TestReadonlyRecompute(unittest.TestCase):
    """Live-weight recompute must match full batch and never touch the ledger."""

    def setUp(self) -> None:
        self.pipe = HairspringPoisePipeline(PipelineConfig(db_path=":memory:"))
        self.batches = _commit_three_batches(self.pipe)

    def tearDown(self) -> None:
        self.pipe.close()

    def test_batched_recompute_matches_full_batch_under_in_use_weights(self) -> None:
        rec = self.pipe.recompute_readonly(
            self.batches[2], caliber_ref="CAL-RC", micro_batch_size=3
        )
        self.assertTrue(rec["read_only"])
        self.assertTrue(rec["batched_matches_full"])
        self.assertEqual(rec["full_top_k_skus"], rec["batched_top_k_skus"])
        self.assertEqual(rec["full_digest"], rec["batched_digest"])
        self.assertEqual(rec["full_updated_weights"], rec["batched_updated_weights"])

    def test_recompute_reproduces_official_persistent_recommendation(self) -> None:
        # A second, identically-driven pipeline produces the official full-batch commit.
        ref = HairspringPoisePipeline(PipelineConfig(db_path=":memory:"))
        try:
            _commit_three_batches(ref)
            official = ref.recommend_batch(
                self.batches[2], caliber_ref="CAL-RC", batch_key="b3", expected_epoch=3
            )
        finally:
            ref.close()

        rec = self.pipe.recompute_readonly(self.batches[2], caliber_ref="CAL-RC")
        self.assertEqual(rec["full_top_k_skus"], [t["poise_sku"] for t in official["top_k"]])
        self.assertEqual(rec["full_updated_weights"], official["weights"])
        self.assertEqual(rec["full_score_sum_str"], official["score_sum_str"])

    def test_recompute_is_read_only_against_ledger_and_live_weights(self) -> None:
        before = self.pipe.inspect_ledger("CAL-RC")
        self.pipe.recompute_readonly(self.batches[2], caliber_ref="CAL-RC")
        after = self.pipe.inspect_ledger("CAL-RC")
        self.assertEqual(before["epoch_state"], after["epoch_state"])
        self.assertEqual(before["active_weights"], after["active_weights"])
        self.assertEqual(len(before["commits"]), len(after["commits"]))
        self.assertEqual(before["commits"], after["commits"])

    def test_recompute_baseline_equals_in_use_weights_not_seed(self) -> None:
        live = self.pipe.inspect_ledger("CAL-RC")["active_weights"]
        rec = self.pipe.recompute_readonly(self.batches[2], caliber_ref="CAL-RC")
        self.assertEqual(rec["baseline_weights"], live)

    def test_parity_audit_anchored_at_live_weights_after_commits(self) -> None:
        report = self.pipe.run_parity_audit(self.batches[2], caliber_ref="CAL-RC")
        self.assertTrue(report["all_modes_equal"])
        # Every mode starts from the same in-use baseline; a fresh seed-weight run
        # would land on different post-step weights once the engine has advanced.
        live = self.pipe.inspect_ledger("CAL-RC")["active_weights"]
        seed_only = PoiseParityAuditService().audit_six_modes(
            [self.pipe.slicer.parse_candidate(x) for x in self.batches[2]],
            caliber_ref="CAL-RC",
        )
        anchored_post = float(report["snapshots"][0]["weights_str"]["inertia_z"])
        seed_post = float(seed_only.snapshots[0].weights_str["inertia_z"])
        self.assertNotAlmostEqual(anchored_post, seed_post, places=9)
        self.assertNotAlmostEqual(seed_post, live["inertia_z"], places=9)

    def test_thousand_candidate_recompute_stays_under_eight_mebibyte(self) -> None:
        big = [
            c.to_dict()
            for c in gen_cands(count=1000, caliber_ref="CAL-THOUSAND", seed=7)
        ]
        rec = self.pipe.recompute_readonly(
            big, caliber_ref="CAL-THOUSAND", micro_batch_size=16
        )
        self.assertEqual(rec["accepted_count"], 1000)
        self.assertTrue(rec["batched_matches_full"])
        self.assertLess(rec["peak_memory_kib"], 8192.0)


class TestAssemblyReleaseVerdict(unittest.TestCase):
    """Old receipts stay traceable but are fenced from assembly release."""

    def setUp(self) -> None:
        self.pipe = HairspringPoisePipeline(PipelineConfig(db_path=":memory:"))
        self.batches = _commit_three_batches(self.pipe)

    def tearDown(self) -> None:
        self.pipe.close()

    def test_head_receipt_may_release(self) -> None:
        verdict = self.pipe.rule_on_assembly_release("CAL-RC", "b2")
        self.assertTrue(verdict["release_allowed"])
        self.assertIsNone(verdict["denied_reason"])
        self.assertIn("assembly_release", verdict["allowed_uses"])
        self.assertEqual(verdict["commit_epoch"], 3)
        self.assertTrue(verdict["weights_match"])

    def test_stale_epoch_receipt_is_fenced_but_kept_traceable(self) -> None:
        verdict = self.pipe.rule_on_assembly_release("CAL-RC", "b0")
        self.assertFalse(verdict["release_allowed"])
        self.assertEqual(verdict["commit_status"], "committed")
        self.assertLess(verdict["commit_epoch"], verdict["current_epoch"])
        self.assertIn("stale_epoch", verdict["denied_reason"])
        self.assertNotIn("assembly_release", verdict["allowed_uses"])
        for use in (
            "ledger_lookup",
            "readonly_parity_audit",
            "readonly_recompute",
            "retraction_traceability",
        ):
            self.assertIn(use, verdict["allowed_uses"])

    def test_weight_advancement_fences_previous_head_receipt(self) -> None:
        # b2 is currently valid; a further commit changes in-use weights and epoch.
        self.pipe.recommend_batch(
            self.batches[0],
            caliber_ref="CAL-RC",
            batch_key="b3",
            expected_epoch=3,
        )
        verdict = self.pipe.rule_on_assembly_release("CAL-RC", "b2")
        self.assertFalse(verdict["release_allowed"])
        self.assertIn("stale_epoch", verdict["denied_reason"])

    def test_rolled_back_receipt_is_fenced(self) -> None:
        self.pipe.rollback_caliber("CAL-RC", target_epoch=1)
        verdict = self.pipe.rule_on_assembly_release("CAL-RC", "b2")
        self.assertFalse(verdict["release_allowed"])
        self.assertEqual(verdict["commit_status"], "rolled_back")
        self.assertIn("rolled_back", verdict["denied_reason"])

    def test_unknown_receipt_is_denied(self) -> None:
        verdict = self.pipe.rule_on_assembly_release("CAL-RC", "does-not-exist")
        self.assertFalse(verdict["release_allowed"])
        self.assertFalse(verdict["commit_found"])
        self.assertEqual(verdict["denied_reason"], "receipt_not_found_in_ledger")

    def test_release_and_recompute_routes_dispatched_over_http(self) -> None:
        router = PoiseApiRouter(self.pipe)
        status, body = router.dispatch(
            "POST",
            "/api/v1/poise/release-verdict",
            body={"caliber_ref": "CAL-RC", "batch_key": "b0"},
        )
        self.assertEqual(status, 200)
        self.assertFalse(body["release_allowed"])

        status_rc, rec = router.dispatch(
            "POST",
            "/api/v1/poise/recompute",
            body={
                "caliber_ref": "CAL-RC",
                "candidates": self.batches[2],
                "micro_batch_size": 3,
            },
        )
        self.assertEqual(status_rc, 200)
        self.assertTrue(rec["batched_matches_full"])
        self.assertTrue(rec["read_only"])

        status_bad, bad = router.dispatch(
            "POST",
            "/api/v1/poise/release-verdict",
            body={"caliber_ref": "CAL-RC"},
        )
        self.assertEqual(status_bad, 400)
        self.assertIn("batch_key", bad["error"])


class TestConcurrentCommitSafety(unittest.TestCase):
    """Concurrent tuning must not fork in-memory weights away from the WAL ledger."""

    def test_parallel_commits_keep_memory_and_ledger_consistent(self) -> None:
        pipe = HairspringPoisePipeline(PipelineConfig(db_path=":memory:"))
        try:
            epochs: list[int] = []
            errors: list[str] = []

            def worker(i: int) -> None:
                raw = [
                    c.to_dict()
                    for c in generate_bench_candidates(
                        count=8, caliber_ref="CAL-CONC", seed=900 + i
                    )
                ]
                try:
                    rep = pipe.recommend_batch(
                        raw, caliber_ref="CAL-CONC", batch_key=f"k{i}"
                    )
                    epochs.append(rep["epoch"])
                except Exception as exc:  # pragma: no cover - defensive capture
                    errors.append(type(exc).__name__)

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(12)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            self.assertEqual(errors, [])
            snap = pipe.inspect_ledger("CAL-CONC")
            self.assertEqual(len(epochs), 12)
            self.assertEqual(snap["epoch_state"]["current_epoch"], 12)
            self.assertEqual(pipe.accumulator.active_epoch("CAL-CONC"), 12)
            self.assertEqual(len(snap["commits"]), 12)
            self.assertEqual(sorted(epochs), list(range(1, 13)))
            latest = max(snap["commits"], key=lambda c: c["epoch"])
            self.assertEqual(latest["weights"], snap["active_weights"])
        finally:
            pipe.close()


if __name__ == "__main__":
    unittest.main()
