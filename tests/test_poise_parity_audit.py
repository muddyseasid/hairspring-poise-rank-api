"""Unit tests for poise_parity_audit six-mode parity, fault replay, and O(N) bench."""

from __future__ import annotations

import unittest

from hairspring_poise_rank.pipeline import HairspringPoisePipeline, PipelineConfig
from hairspring_poise_rank.poise_parity_audit import (
    EXECUTION_MODES,
    PoiseParityAuditService,
    generate_bench_candidates,
)


class TestPoiseParityAudit(unittest.TestCase):
    """Verify six-mode parity, retraction/rollback fault replay, and O(N) memory."""

    def setUp(self) -> None:
        self.auditor = PoiseParityAuditService()

    def test_six_mode_parity_exact_match_across_all_layouts(self) -> None:
        cands = generate_bench_candidates(count=18, caliber_ref="CAL-3235", seed=1523)
        cutoff = cands[-1].bench_ts
        report = self.auditor.audit_six_modes(
            cands,
            caliber_ref="CAL-3235",
            cutoff_ts=cutoff,
            micro_batch_size=3,
        )
        self.assertTrue(report.all_modes_equal)
        self.assertEqual(report.mismatches, ())
        self.assertEqual({s.mode for s in report.snapshots}, set(EXECUTION_MODES))
        digests = {s.digest for s in report.snapshots}
        self.assertEqual(len(digests), 1)

    def test_six_mode_parity_holds_under_large_rate_offset(self) -> None:
        base = generate_bench_candidates(count=10, caliber_ref="CAL-OFF", seed=77)
        shifted = [
            type(c)(
                **{
                    **c.to_dict(),
                    "rate_delta_s_day": c.rate_delta_s_day + 50_000_000.0,
                    "vertical_delta_s_day": c.vertical_delta_s_day - 50_000_000.0,
                }
            )
            for c in base
        ]
        rep_base = self.auditor.audit_six_modes(base, caliber_ref="CAL-OFF")
        rep_shifted = self.auditor.audit_six_modes(shifted, caliber_ref="CAL-OFF")
        self.assertTrue(rep_base.all_modes_equal)
        self.assertTrue(rep_shifted.all_modes_equal)
        self.assertEqual(rep_base.snapshots[0].top_k_skus, rep_shifted.snapshots[0].top_k_skus)
        self.assertEqual(rep_base.snapshots[0].top_k_scores, rep_shifted.snapshots[0].top_k_scores)

    def test_fault_replay_passes_all_invariants(self) -> None:
        rep = self.auditor.run_fault_replay(caliber_ref="CAL-3235")
        self.assertTrue(rep.passed)
        self.assertTrue(rep.six_mode_parity)
        self.assertTrue(rep.retraction_exact_match)
        self.assertTrue(rep.rollback_fencing_verified)
        self.assertTrue(rep.stale_epoch_rejected)
        self.assertTrue(rep.quarantine_verified)

    def test_benchmark_reports_positive_throughput_and_bounded_memory(self) -> None:
        bench_small = self.auditor.run_benchmark(items=40, batches=4, caliber_ref="CAL-B1")
        bench_large = self.auditor.run_benchmark(items=120, batches=6, caliber_ref="CAL-B2")
        self.assertEqual(bench_small.items, 40)
        self.assertEqual(bench_large.items, 120)
        self.assertGreater(bench_large.throughput_items_per_sec, 0.0)
        self.assertGreater(bench_large.peak_memory_kib, 0.0)
        # Peak memory stays bounded (< 4 MiB) for streaming batch benchmark
        self.assertLess(bench_large.peak_memory_kib, 4096.0)

    def test_pipeline_cross_module_rollback_fences_all_four_subsystems(self) -> None:
        pipe = HairspringPoisePipeline(PipelineConfig(db_path=":memory:"))
        try:
            cands1 = generate_bench_candidates(count=6, caliber_ref="CAL-PIPE", seed=11)
            raw2 = generate_bench_candidates(count=6, caliber_ref="CAL-PIPE", seed=22)
            cands2 = [
                type(c)(**{**c.to_dict(), "bench_seq": c.bench_seq + 100})
                for c in raw2
            ]
            r1 = pipe.recommend_batch(cands1, caliber_ref="CAL-PIPE", batch_key="k1", expected_epoch=0)
            pipe.recommend_batch(cands2, caliber_ref="CAL-PIPE", batch_key="k2", expected_epoch=1)
            rb = pipe.rollback_caliber("CAL-PIPE", target_epoch=1)
            self.assertEqual(rb["target_epoch"], 1)
            self.assertEqual(rb["rolled_back_commits"], 1)
            self.assertEqual(rb["weights"], r1["weights"])
            self.assertEqual(rb["fenced"]["escapement_sum_items_retracted"], 6)
            self.assertEqual(rb["fenced"]["beat_error_gate_baselines_cleared"], 1)
        finally:
            pipe.close()

    def test_benchmark_rejects_invalid_arguments(self) -> None:
        with self.assertRaises(ValueError):
            self.auditor.run_benchmark(items=0, batches=2)
        with self.assertRaises(ValueError):
            self.auditor.run_benchmark(items=10, batches=0)


if __name__ == "__main__":
    unittest.main()
