"""Unit tests for isochron_norm offset-invariant standardization."""

from __future__ import annotations

import unittest
from fractions import Fraction

from hairspring_poise_rank.balance_cand_slice import BalanceCandidate
from hairspring_poise_rank.isochron_norm import (
    FEATURE_NAMES,
    IsochronNormService,
    NormConfig,
    exact_fraction,
    median_of_three_anchor,
)


def _cand(seq: int, rate: float, vert: float, amp: float = 285.0) -> BalanceCandidate:
    return BalanceCandidate(
        caliber_ref="CAL-3235",
        poise_sku=f"PS-AU-{seq:02d}",
        bench_seq=seq,
        bench_ts=1000.0 + seq,
        inertia_mg_mm2=11.0 + 0.1 * seq,
        amplitude_deg=amp + seq,
        rate_delta_s_day=rate,
        vertical_delta_s_day=vert,
        lift_angle_deg=52.0 + (seq % 2),
        beat_freq_vph=28800.0,
        beat_error_ms=0.1,
    )


class TestIsochronNorm(unittest.TestCase):
    """Verify shift invariance, zero-variance guard, empty caliber, and epoch fencing."""

    def setUp(self) -> None:
        self.svc = IsochronNormService(NormConfig(variance_floor=1e-12, quantize_decimals=12))

    def test_large_offset_shift_invariance_prevents_cancellation(self) -> None:
        base_rates = [-1.25, -0.35, 0.15, 0.65, 1.80]
        base_verts = [-0.90, -0.20, 0.05, 0.45, 1.10]
        offset = 1_000_000_000.0

        plain = [_cand(i + 1, base_rates[i], base_verts[i]) for i in range(5)]
        shifted = [
            _cand(i + 1, base_rates[i] + offset, base_verts[i] + offset)
            for i in range(5)
        ]

        res_plain = self.svc.normalize(plain, caliber_ref="CAL-A", epoch=0)
        res_shifted = self.svc.normalize(shifted, caliber_ref="CAL-B", epoch=0)

        for r1, r2 in zip(res_plain.records, res_shifted.records):
            self.assertEqual(r1.z_features["rate_delta_z"], r2.z_features["rate_delta_z"])
            self.assertEqual(r1.z_features["vertical_delta_z"], r2.z_features["vertical_delta_z"])

    def test_zero_variance_features_yield_zero_z_scores(self) -> None:
        rows = [
            BalanceCandidate(
                caliber_ref="CAL-ZERO",
                poise_sku=f"PS-Z-{i}",
                bench_seq=i,
                bench_ts=100.0 + i,
                inertia_mg_mm2=11.5,
                amplitude_deg=290.0,
                rate_delta_s_day=0.25,
                vertical_delta_s_day=-0.10,
                lift_angle_deg=53.0,
                beat_freq_vph=28800.0,
            )
            for i in range(1, 5)
        ]
        res = self.svc.normalize(rows, caliber_ref="CAL-ZERO", epoch=0)
        self.assertFalse(res.is_empty)
        for name in FEATURE_NAMES:
            self.assertTrue(res.moments[name].zero_variance)
        for rec in res.records:
            for name in FEATURE_NAMES:
                self.assertEqual(rec.z_features[name], Fraction(0, 1))

    def test_empty_caliber_returns_safe_empty_result(self) -> None:
        res = self.svc.normalize([], caliber_ref="CAL-EMPTY", epoch=0)
        self.assertTrue(res.is_empty)
        self.assertEqual(res.records, ())
        for name in FEATURE_NAMES:
            self.assertEqual(res.moments[name].count, 0)
            self.assertTrue(res.moments[name].zero_variance)

    def test_permutation_invariance_of_standardized_outputs(self) -> None:
        rows = [_cand(i, -1.0 + 0.6 * i, 0.8 - 0.3 * i) for i in range(1, 7)]
        fwd = self.svc.normalize(rows, caliber_ref="CAL-P1", epoch=0)
        rev = self.svc.normalize(list(reversed(rows)), caliber_ref="CAL-P2", epoch=0)
        self.assertEqual(
            [r.z_features for r in fwd.records],
            [r.z_features for r in rev.records],
        )

    def test_median_of_three_anchor_and_exact_fraction_conversion(self) -> None:
        vals = [exact_fraction(10.0), exact_fraction(1.0), exact_fraction(4.0), exact_fraction(8.0)]
        self.assertEqual(median_of_three_anchor(vals), Fraction(8, 1))
        self.assertEqual(median_of_three_anchor([]), Fraction(0, 1))
        self.assertEqual(exact_fraction("0.125"), Fraction(1, 8))

    def test_epoch_fencing_purges_rolled_back_cached_moments(self) -> None:
        rows = [_cand(i, 0.2 * i, -0.1 * i) for i in range(1, 5)]
        self.svc.normalize(rows, caliber_ref="CAL-FENCE", epoch=0)
        self.svc.normalize(rows, caliber_ref="CAL-FENCE", epoch=1)
        self.svc.normalize(rows, caliber_ref="CAL-FENCE", epoch=2)
        cleared = self.svc.fence_epoch("CAL-FENCE", target_epoch=0)
        self.assertEqual(cleared, 2)
        self.assertIsNotNone(self.svc.get_cached_moments("CAL-FENCE", epoch=0))
        self.assertIsNone(self.svc.get_cached_moments("CAL-FENCE", epoch=1))
        self.assertIsNone(self.svc.get_cached_moments("CAL-FENCE", epoch=2))


if __name__ == "__main__":
    unittest.main()
