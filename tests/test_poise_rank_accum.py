"""Unit tests for poise_rank_accum elastic-net micro-batch gradient accumulation."""

from __future__ import annotations

import unittest
from fractions import Fraction

from hairspring_poise_rank.balance_cand_slice import BalanceCandidate
from hairspring_poise_rank.isochron_norm import IsochronNormService
from hairspring_poise_rank.poise_rank_accum import (
    AccumConfig,
    PoiseRankAccumService,
    StaleEpochError,
    soft_threshold,
)


def _sample_records(count: int = 8) -> tuple:
    cands = [
        BalanceCandidate(
            caliber_ref="CAL-3235",
            poise_sku=f"PS-PT-{i:02d}",
            bench_seq=i,
            bench_ts=2000.0 + i,
            inertia_mg_mm2=10.8 + 0.25 * i,
            amplitude_deg=270.0 + 4.5 * i,
            rate_delta_s_day=-1.8 + 0.5 * i,
            vertical_delta_s_day=1.1 - 0.3 * i,
            lift_angle_deg=52.0 + (i % 3),
            beat_freq_vph=28800.0,
            beat_error_ms=0.06 + 0.01 * i,
            target_quality=-0.5 + 0.3 * i,
        )
        for i in range(1, count + 1)
    ]
    return IsochronNormService().normalize(cands, caliber_ref="CAL-3235", epoch=0).records


class TestPoiseRankAccum(unittest.TestCase):
    """Verify micro-batch weight equivalence, clipping, decay, and rollback wipe."""

    def test_single_micro_full_and_reversed_stage_produce_identical_weights(self) -> None:
        recs = _sample_records(8)
        cfg = AccumConfig(learning_rate=0.06, l1_penalty=0.005, l2_penalty=0.02)

        s_full = PoiseRankAccumService(cfg)
        s_full.stage_micro_batch("CAL-3235", recs, epoch=0)
        rep_full = s_full.commit_staged("CAL-3235", epoch=0)

        s_micro = PoiseRankAccumService(cfg)
        for idx in range(0, len(recs), 3):
            s_micro.stage_micro_batch("CAL-3235", recs[idx : idx + 3], epoch=0)
        rep_micro = s_micro.commit_staged("CAL-3235", epoch=0)

        s_single = PoiseRankAccumService(cfg)
        for rec in reversed(recs):
            s_single.stage_micro_batch("CAL-3235", [rec], epoch=0)
        rep_single = s_single.commit_staged("CAL-3235", epoch=0)

        self.assertEqual(rep_full.weights_str, rep_micro.weights_str)
        self.assertEqual(rep_full.weights_str, rep_single.weights_str)
        self.assertEqual(rep_micro.micro_batches_merged, 3)
        self.assertEqual(rep_single.micro_batches_merged, 8)

    def test_gradient_norm_clipping_engages_under_extreme_targets(self) -> None:
        recs = list(_sample_records(4))
        extreme = []
        for idx, r in enumerate(recs):
            c = r.candidate
            extreme.append(
                BalanceCandidate(
                    caliber_ref=c.caliber_ref,
                    poise_sku=c.poise_sku,
                    bench_seq=c.bench_seq,
                    bench_ts=c.bench_ts,
                    inertia_mg_mm2=c.inertia_mg_mm2,
                    amplitude_deg=c.amplitude_deg,
                    rate_delta_s_day=c.rate_delta_s_day,
                    vertical_delta_s_day=c.vertical_delta_s_day,
                    lift_angle_deg=c.lift_angle_deg,
                    beat_freq_vph=c.beat_freq_vph,
                    beat_error_ms=c.beat_error_ms,
                    target_quality=50.0 * (idx - 1.5),
                )
            )
        norm_ext = IsochronNormService().normalize(extreme, caliber_ref="CAL-3235", epoch=0).records
        svc = PoiseRankAccumService(AccumConfig(grad_norm_clip=0.5))
        svc.stage_micro_batch("CAL-3235", norm_ext, epoch=0)
        rep = svc.commit_staged("CAL-3235", epoch=0)
        self.assertTrue(rep.clipped)
        self.assertGreater(rep.grad_norm_before_clip, 0.5)

    def test_bench_decay_reduces_effective_learning_rate_each_epoch(self) -> None:
        recs = _sample_records(4)
        svc = PoiseRankAccumService(AccumConfig(learning_rate=0.1, bench_decay=0.8))
        svc.stage_micro_batch("CAL-3235", recs, epoch=0)
        r0 = svc.commit_staged("CAL-3235", epoch=0)
        svc.stage_micro_batch("CAL-3235", recs, epoch=1)
        r1 = svc.commit_staged("CAL-3235", epoch=1)
        self.assertAlmostEqual(r0.effective_lr, 0.1, places=6)
        self.assertAlmostEqual(r1.effective_lr, 0.08, places=6)

    def test_rollback_atomically_wipes_staged_buffer_and_restores_weights(self) -> None:
        recs = _sample_records(6)
        svc = PoiseRankAccumService()
        w0 = svc.current_weights("CAL-3235")
        svc.stage_micro_batch("CAL-3235", recs[:3], epoch=0)
        svc.commit_staged("CAL-3235", epoch=0)
        svc.stage_micro_batch("CAL-3235", recs[3:], epoch=1)
        self.assertEqual(svc.staged_count("CAL-3235"), 3)

        wiped = svc.rollback_and_wipe("CAL-3235", target_epoch=0)
        self.assertEqual(wiped, 3)
        self.assertEqual(svc.staged_count("CAL-3235"), 0)
        self.assertEqual(svc.active_epoch("CAL-3235"), 0)
        self.assertEqual(svc.current_weights("CAL-3235"), w0)

    def test_stale_epoch_fencing_blocks_stage_and_commit(self) -> None:
        recs = _sample_records(4)
        svc = PoiseRankAccumService()
        with self.assertRaises(StaleEpochError):
            svc.stage_micro_batch("CAL-3235", recs, epoch=2)
        with self.assertRaises(StaleEpochError):
            svc.commit_staged("CAL-3235", epoch=1)

    def test_soft_threshold_exact_l1_proximal_operator(self) -> None:
        self.assertEqual(soft_threshold(Fraction(5, 10), Fraction(2, 10)), Fraction(3, 10))
        self.assertEqual(soft_threshold(Fraction(-5, 10), Fraction(2, 10)), Fraction(-3, 10))
        self.assertEqual(soft_threshold(Fraction(1, 10), Fraction(2, 10)), Fraction(0, 1))


if __name__ == "__main__":
    unittest.main()
