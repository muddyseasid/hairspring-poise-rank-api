"""Unit tests for beat_error_gate drift detection, safe weighting, and quarantine."""

from __future__ import annotations

import math
import unittest

from hairspring_poise_rank.balance_cand_slice import BalanceCandidate, ShardBucket
from hairspring_poise_rank.beat_error_gate import (
    BeatErrorGateService,
    BeatGateConfig,
    PolicyEpochError,
    safe_normalized_weights,
)


def _bucket(shard_id: int, beat_errors: list[float]) -> ShardBucket:
    cands = tuple(
        BalanceCandidate(
            caliber_ref="CAL-3235",
            poise_sku=f"PS-S{shard_id}-{idx}",
            bench_seq=shard_id * 100 + idx,
            bench_ts=1000.0 + idx,
            inertia_mg_mm2=11.4,
            amplitude_deg=288.0,
            rate_delta_s_day=0.1,
            vertical_delta_s_day=0.05,
            lift_angle_deg=52.0,
            beat_freq_vph=28800.0,
            beat_error_ms=be,
        )
        for idx, be in enumerate(beat_errors, start=1)
    )
    return ShardBucket(shard_id=shard_id, candidates=cands)


class TestBeatErrorGate(unittest.TestCase):
    """Verify overflow-safe weighting, outlier shard quarantine, drift, and policy fence."""

    def setUp(self) -> None:
        self.svc = BeatErrorGateService(
            BeatGateConfig(
                max_beat_error_ms=0.85,
                quarantine_sigma=3.0,
                drift_alert_threshold=0.30,
                temperature=1.0,
            )
        )

    def test_safe_normalized_weights_handles_extreme_positive_and_negative_scores(self) -> None:
        huge_pos = safe_normalized_weights({0: 1200.0, 1: 1201.0, 2: 1199.0})
        self.assertTrue(all(math.isfinite(v) for v in huge_pos.values()))
        self.assertAlmostEqual(sum(huge_pos.values()), 1.0, places=9)
        self.assertGreater(huge_pos[1], huge_pos[0])

        huge_neg = safe_normalized_weights({0: -1500.0, 1: -1500.5, 2: -2500.0})
        self.assertTrue(all(math.isfinite(v) for v in huge_neg.values()))
        self.assertAlmostEqual(sum(huge_neg.values()), 1.0, places=9)
        self.assertEqual(huge_neg[2], 0.0)

    def test_quarantines_shard_exceeding_hard_beat_error_limit(self) -> None:
        shards = [
            _bucket(0, [0.10, 0.12]),
            _bucket(1, [0.14, 0.11]),
            _bucket(2, [2.40, 2.60]),
            _bucket(3, [0.13, 0.15]),
        ]
        rep = self.svc.evaluate_shards("CAL-3235", shards, epoch=0)
        self.assertEqual(rep.quarantined_shards, (2,))
        self.assertNotIn(2, rep.shard_weights)
        self.assertAlmostEqual(sum(rep.shard_weights.values()), 1.0, places=9)

    def test_quarantines_peer_outlier_shard_below_hard_limit(self) -> None:
        shards = [
            _bucket(0, [0.05, 0.06]),
            _bucket(1, [0.06, 0.05]),
            _bucket(2, [0.05, 0.07]),
            _bucket(3, [0.75, 0.78]),
        ]
        rep = self.svc.evaluate_shards("CAL-3235", shards, epoch=0)
        self.assertIn(3, rep.quarantined_shards)
        self.assertNotIn(3, rep.shard_weights)

    def test_cross_batch_beat_error_drift_alert_triggers(self) -> None:
        shards_e0 = [_bucket(0, [0.08, 0.10]), _bucket(1, [0.09, 0.11])]
        rep0 = self.svc.evaluate_shards("CAL-DRIFT", shards_e0, epoch=0)
        self.assertFalse(rep0.drift_alert)

        shards_e1 = [_bucket(0, [0.55, 0.60]), _bucket(1, [0.58, 0.62])]
        rep1 = self.svc.evaluate_shards("CAL-DRIFT", shards_e1, epoch=1)
        self.assertTrue(rep1.drift_alert)
        self.assertGreater(rep1.drift_delta_ms, 0.30)

    def test_policy_epoch_fencing_resets_baselines_and_rejects_stale_policy(self) -> None:
        shards = [_bucket(0, [0.10]), _bucket(1, [0.12])]
        self.svc.evaluate_shards("CAL-POL", shards, epoch=0, policy_epoch=0)
        self.svc.evaluate_shards("CAL-POL", [_bucket(0, [0.50])], epoch=1, policy_epoch=0)
        removed = self.svc.fence_policy_epoch("CAL-POL", target_epoch=0)
        self.assertEqual(removed, 1)
        self.assertEqual(self.svc.policy_epoch("CAL-POL"), 1)
        self.assertAlmostEqual(self.svc.baseline_beat_error("CAL-POL") or 0.0, 0.11, places=5)
        with self.assertRaises(PolicyEpochError):
            self.svc.evaluate_shards("CAL-POL", shards, epoch=1, policy_epoch=0)

    def test_empty_shards_return_empty_weights_without_error(self) -> None:
        shards = [ShardBucket(shard_id=0, candidates=()), ShardBucket(shard_id=1, candidates=())]
        rep = self.svc.evaluate_shards("CAL-EMPTY", shards, epoch=0)
        self.assertEqual(rep.shard_weights, {})
        self.assertFalse(rep.drift_alert)


if __name__ == "__main__":
    unittest.main()
