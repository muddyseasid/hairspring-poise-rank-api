"""Unit tests for escapement_sum exact rational score reduction and retraction."""

from __future__ import annotations

import unittest
from fractions import Fraction

from hairspring_poise_rank.balance_cand_slice import BalanceCandidate
from hairspring_poise_rank.escapement_sum import (
    EscapementSumService,
    ScoringConfig,
    quantize_fraction,
)
from hairspring_poise_rank.isochron_norm import IsochronNormService


def _build_records(count: int = 8) -> tuple:
    cands = [
        BalanceCandidate(
            caliber_ref="CAL-3235",
            poise_sku=f"PS-AU-{i:02d}",
            bench_seq=i,
            bench_ts=1000.0 + i * 10.0,
            inertia_mg_mm2=11.0 + 0.15 * i,
            amplitude_deg=275.0 + 3.0 * i,
            rate_delta_s_day=-1.2 + 0.35 * i,
            vertical_delta_s_day=0.9 - 0.25 * i,
            lift_angle_deg=52.0 + (i % 2),
            beat_freq_vph=28800.0,
            beat_error_ms=0.05 + 0.02 * (i % 3),
        )
        for i in range(1, count + 1)
    ]
    return IsochronNormService().normalize(cands, caliber_ref="CAL-3235", epoch=0).records


class TestEscapementSum(unittest.TestCase):
    """Verify exact Fraction reduction, Top-K tie-breaking, and late retraction."""

    def setUp(self) -> None:
        self.svc = EscapementSumService(ScoringConfig(top_k=4, quantize_decimals=12))

    def test_partial_merge_matches_full_and_single_reduction(self) -> None:
        recs = _build_records(9)
        full_acc = self.svc.build_partial("CAL-3235", recs, epoch=0)
        single_parts = [self.svc.build_partial("CAL-3235", [r], epoch=0) for r in recs]
        micro_parts = [
            self.svc.build_partial("CAL-3235", recs[i : i + 3], epoch=0)
            for i in range(0, len(recs), 3)
        ]
        merged_single = self.svc.merge_partials("CAL-3235", list(reversed(single_parts)))
        merged_micro = self.svc.merge_partials("CAL-3235", micro_parts)

        r_full = self.svc.readout(full_acc)
        r_single = self.svc.readout(merged_single)
        r_micro = self.svc.readout(merged_micro)
        self.assertEqual(r_full.digest, r_single.digest)
        self.assertEqual(r_full.digest, r_micro.digest)
        self.assertEqual(r_full.score_sum_str, r_single.score_sum_str)
        self.assertEqual(r_full.top_k, r_micro.top_k)

    def test_deterministic_tie_breaking_on_equal_scores(self) -> None:
        cands = [
            BalanceCandidate(
                caliber_ref="CAL-TIE",
                poise_sku=sku,
                bench_seq=seq,
                bench_ts=100.0,
                inertia_mg_mm2=11.5,
                amplitude_deg=290.0,
                rate_delta_s_day=0.0,
                vertical_delta_s_day=0.0,
                lift_angle_deg=52.0,
                beat_freq_vph=28800.0,
                beat_error_ms=0.10,
            )
            for sku, seq in [("PS-B", 2), ("PS-A", 3), ("PS-A", 1)]
        ]
        recs = IsochronNormService().normalize(cands, caliber_ref="CAL-TIE", epoch=0).records
        rep = self.svc.absorb_records("CAL-TIE", recs, epoch=0)
        self.assertEqual(
            [(x.poise_sku, x.bench_seq) for x in rep.top_k],
            [("PS-A", 1), ("PS-A", 3), ("PS-B", 2)],
        )

    def test_late_screw_retraction_matches_never_seen_exactly(self) -> None:
        recs = _build_records(8)
        svc_a = EscapementSumService(ScoringConfig(top_k=5))
        svc_b = EscapementSumService(ScoringConfig(top_k=5))

        svc_a.absorb_records("CAL-3235", recs, epoch=1)
        victim = recs[3]
        key = (victim.candidate.caliber_ref, victim.candidate.poise_sku, victim.candidate.bench_seq)
        receipt = svc_a.retract_candidate("CAL-3235", key)
        self.assertTrue(receipt.retracted)
        self.assertEqual(receipt.remaining_count, 7)

        ref_rep = svc_b.absorb_records("CAL-3235", [r for r in recs if r is not victim], epoch=1)
        self.assertEqual(receipt.updated_digest, ref_rep.digest)
        self.assertEqual(svc_a.current_report("CAL-3235").score_sum_str, ref_rep.score_sum_str)

    def test_epoch_fencing_retracts_only_newer_epochs(self) -> None:
        recs = _build_records(6)
        self.svc.absorb_records("CAL-3235", recs[:3], epoch=1)
        self.svc.absorb_records("CAL-3235", recs[3:], epoch=2)
        removed = self.svc.fence_epoch("CAL-3235", target_epoch=1)
        self.assertEqual(removed, 3)
        self.assertEqual(self.svc.current_report("CAL-3235").active_count, 3)

    def test_quantize_fraction_fixed_12_decimal_format(self) -> None:
        self.assertEqual(quantize_fraction(Fraction(1, 3), decimals=12), "0.333333333333")
        self.assertEqual(quantize_fraction(Fraction(-0, 1), decimals=12), "0.000000000000")

    def test_merge_partials_rejects_mismatched_caliber(self) -> None:
        recs = _build_records(3)
        part = self.svc.build_partial("CAL-3235", recs, epoch=0)
        with self.assertRaises(ValueError):
            self.svc.merge_partials("CAL-OTHER", [part])


if __name__ == "__main__":
    unittest.main()
