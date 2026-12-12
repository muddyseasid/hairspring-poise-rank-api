"""Unit tests for balance_cand_slice causal cutoff, masking, and sharding."""

from __future__ import annotations

import math
import unittest

from hairspring_poise_rank.balance_cand_slice import (
    BalanceCandidate,
    BalanceCandSliceService,
    SliceConfig,
    canonical_key,
    compute_payload_hash,
)


def _make_cand(
    sku: str = "PS-AU-01",
    seq: int = 1,
    ts: float = 1000.0,
    caliber: str = "CAL-3235",
    **overrides: object,
) -> BalanceCandidate:
    base: dict[str, object] = {
        "caliber_ref": caliber,
        "poise_sku": sku,
        "bench_seq": seq,
        "bench_ts": ts,
        "inertia_mg_mm2": 11.4,
        "amplitude_deg": 288.0,
        "rate_delta_s_day": -0.4,
        "vertical_delta_s_day": 0.3,
        "lift_angle_deg": 53.0,
        "beat_freq_vph": 28800.0,
        "beat_error_ms": 0.08,
        "target_quality": 0.85,
    }
    base.update(overrides)
    return BalanceCandidate(**base)  # type: ignore[arg-type]


class TestBalanceCandSlice(unittest.TestCase):
    """Verify causal bench-log cutoff, padding/non-finite isolation, and sharding."""

    def setUp(self) -> None:
        self.svc = BalanceCandSliceService(SliceConfig(shard_count=4))

    def test_causal_cutoff_excludes_future_bench_logs(self) -> None:
        rows = [
            _make_cand("PS-AU-01", seq=1, ts=995.0),
            _make_cand("PS-AU-02", seq=2, ts=1000.0),
            _make_cand("PS-AU-03", seq=3, ts=1000.001),
            _make_cand("PS-AU-04", seq=4, ts=1050.0),
        ]
        outcome = self.svc.slice_candidates(rows, caliber_ref="CAL-3235", cutoff_ts=1000.0)
        self.assertEqual(outcome.stats.accepted, 2)
        self.assertEqual(outcome.stats.dropped_future, 2)
        self.assertEqual([c.poise_sku for c in outcome.candidates], ["PS-AU-01", "PS-AU-02"])

    def test_padding_mask_rejected_and_non_finite_isolation(self) -> None:
        valid = _make_cand("PS-AU-01", seq=1, ts=900.0)
        rows = [
            valid,
            _make_cand("PAD_ZERO_01", seq=2, ts=901.0),
            _make_cand("PS-AU-02", seq=3, ts=902.0, is_padding=True),
            _make_cand("PS-AU-03", seq=4, ts=903.0, mask=0),
            _make_cand("PS-AU-04", seq=5, ts=904.0, rejected=True),
            _make_cand("PS-AU-05", seq=6, ts=905.0, inertia_mg_mm2=math.nan),
            _make_cand("PS-AU-06", seq=7, ts=906.0, rate_delta_s_day=math.inf),
            _make_cand("PS-AU-07", seq=8, ts=907.0, beat_error_ms=-0.2),
        ]
        outcome = self.svc.slice_candidates(rows, caliber_ref="CAL-3235", cutoff_ts=1000.0)
        self.assertEqual(outcome.candidates, (valid,))
        self.assertEqual(outcome.stats.dropped_padding, 3)
        self.assertEqual(outcome.stats.dropped_rejected, 1)
        self.assertEqual(outcome.stats.dropped_non_finite, 3)

    def test_canonical_sorting_and_order_independent_payload_hash(self) -> None:
        a = _make_cand("PS-PT-02", seq=2, ts=100.0)
        b = _make_cand("PS-AU-01", seq=1, ts=101.0)
        c = _make_cand("PS-AU-01", seq=3, ts=102.0)
        out_fwd = self.svc.slice_candidates([a, b, c], caliber_ref="CAL-3235")
        out_rev = self.svc.slice_candidates([c, b, a], caliber_ref="CAL-3235")
        self.assertEqual(out_fwd.candidates, out_rev.candidates)
        self.assertEqual([canonical_key(x) for x in out_fwd.candidates], [
            ("CAL-3235", "PS-AU-01", 1),
            ("CAL-3235", "PS-AU-01", 3),
            ("CAL-3235", "PS-PT-02", 2),
        ])
        self.assertEqual(out_fwd.payload_hash, out_rev.payload_hash)
        self.assertEqual(compute_payload_hash([a, b, c]), compute_payload_hash([c, a, b]))

    def test_deterministic_sharding_partitions_all_candidates(self) -> None:
        rows = [_make_cand(f"PS-TI-{i:02d}", seq=i, ts=100.0 + i) for i in range(1, 13)]
        out1 = self.svc.slice_candidates(rows, caliber_ref="CAL-3235")
        out2 = self.svc.slice_candidates(list(reversed(rows)), caliber_ref="CAL-3235")
        self.assertEqual(len(out1.shards), 4)
        self.assertEqual(out1.shards, out2.shards)
        total = sum(len(b.candidates) for b in out1.shards)
        self.assertEqual(total, 12)

    def test_duplicate_canonical_keys_are_deduplicated(self) -> None:
        first = _make_cand("PS-AU-01", seq=5, ts=200.0, rate_delta_s_day=0.5)
        dup = _make_cand("PS-AU-01", seq=5, ts=200.0, rate_delta_s_day=0.5)
        outcome = self.svc.slice_candidates([first, dup], caliber_ref="CAL-3235")
        self.assertEqual(outcome.stats.accepted, 1)
        self.assertEqual(outcome.stats.dropped_duplicate, 1)

    def test_dict_parsing_and_micro_batch_splitting(self) -> None:
        raw_dicts = [
            _make_cand(f"PS-GL-{i:02d}", seq=i, ts=500.0 + i).to_dict()
            for i in range(1, 8)
        ]
        outcome = self.svc.slice_candidates(raw_dicts, caliber_ref="CAL-3235")
        chunks = self.svc.split_micro_batches(outcome.candidates, batch_size=3)
        self.assertEqual([len(ch) for ch in chunks], [3, 3, 1])
        with self.assertRaises(ValueError):
            self.svc.split_micro_batches(outcome.candidates, batch_size=0)


if __name__ == "__main__":
    unittest.main()
