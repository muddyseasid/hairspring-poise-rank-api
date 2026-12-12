"""Beat-error drift detector, safe exponential weighting, and shard quarantine."""

from __future__ import annotations

import math
import statistics
from typing import Mapping, Sequence

from hairspring_poise_rank.balance_cand_slice.contracts import ShardBucket
from hairspring_poise_rank.beat_error_gate.contracts import (
    BeatGateConfig,
    DriftGateReport,
    PolicyEpochError,
    ShardHealth,
)


def safe_normalized_weights(
    scores: Mapping[int, float],
    temperature: float = 1.0,
) -> dict[int, float]:
    """Compute overflow/underflow-safe normalized exponential weights summing to 1."""
    if not scores:
        return {}
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    keys = sorted(scores.keys())
    scaled = {k: float(scores[k]) / temperature for k in keys}
    max_val = max(scaled.values())
    exps: dict[int, float] = {}
    for k in keys:
        shifted = scaled[k] - max_val
        if shifted < -700.0:
            exps[k] = 0.0
        else:
            exps[k] = math.exp(shifted)
    total = sum(exps.values())
    if total <= 0.0 or not math.isfinite(total):
        uniform = 1.0 / len(keys)
        return {k: uniform for k in keys}
    return {k: round(exps[k] / total, 12) for k in keys}


class BeatErrorGateService:
    """Monitors cross-batch beat-error drift and quarantines out-of-poise shards."""

    def __init__(self, config: BeatGateConfig | None = None) -> None:
        self._config = config or BeatGateConfig()
        self._baseline_history: dict[str, dict[int, float]] = {}
        self._policy_epochs: dict[str, int] = {}
        self._quarantined_history: dict[str, dict[int, tuple[int, ...]]] = {}

    @property
    def config(self) -> BeatGateConfig:
        """Return active gate configuration."""
        return self._config

    def policy_epoch(self, caliber_ref: str) -> int:
        """Return active policy epoch for the caliber."""
        return self._policy_epochs.get(caliber_ref, 0)

    def baseline_beat_error(self, caliber_ref: str) -> float | None:
        """Return latest committed beat-error baseline if present."""
        hist = self._baseline_history.get(caliber_ref)
        if not hist:
            return None
        latest_ep = max(hist.keys())
        return hist[latest_ep]

    def evaluate_shards(
        self,
        caliber_ref: str,
        shards: Sequence[ShardBucket],
        shard_scores: Mapping[int, float] | None = None,
        epoch: int = 0,
        policy_epoch: int | None = None,
    ) -> DriftGateReport:
        """Detect outlier shards, compute safe normalized weights, and measure drift."""
        active_policy = self._policy_epochs.get(caliber_ref, 0)
        if policy_epoch is not None and policy_epoch != active_policy:
            raise PolicyEpochError(
                f"Stale policy epoch {policy_epoch} for {caliber_ref}; active is {active_policy}"
            )

        non_empty = [b for b in shards if len(b.candidates) > 0]
        shard_means: dict[int, float] = {}
        for bucket in non_empty:
            mean_be = sum(c.beat_error_ms for c in bucket.candidates) / len(bucket.candidates)
            shard_means[bucket.shard_id] = mean_be

        median_be = statistics.median(shard_means.values()) if shard_means else 0.0
        deviations = [abs(val - median_be) for val in shard_means.values()]
        mad = statistics.median(deviations) if deviations else 0.0
        robust_scale = max(1.4826 * mad, 0.05)

        quarantined_ids: list[int] = []
        active_scores: dict[int, float] = {}
        reasons: dict[int, str] = {}
        raw_score_map: dict[int, float] = {}

        for bucket in shards:
            sid = bucket.shard_id
            if not bucket.candidates:
                raw_score_map[sid] = 0.0
                reasons[sid] = "empty_shard"
                continue
            mean_be = shard_means[sid]
            raw_val = (
                float(shard_scores[sid])
                if shard_scores is not None and sid in shard_scores
                else -mean_be
            )
            raw_score_map[sid] = raw_val
            exceeds_hard = mean_be > self._config.max_beat_error_ms
            exceeds_peer = (
                len(non_empty) >= 3
                and (mean_be - median_be) > self._config.quarantine_sigma * robust_scale
            )
            if exceeds_hard or exceeds_peer:
                quarantined_ids.append(sid)
                reasons[sid] = "beat_error_limit" if exceeds_hard else "outlier_peer_drift"
            else:
                active_scores[sid] = raw_val
                reasons[sid] = "healthy"

        normalized = safe_normalized_weights(
            active_scores,
            temperature=self._config.temperature,
        )

        healthy_values = [
            shard_means[sid] for sid in active_scores.keys() if sid in shard_means
        ]
        if healthy_values:
            current_be = sum(healthy_values) / len(healthy_values)
        elif shard_means:
            current_be = sum(shard_means.values()) / len(shard_means)
        else:
            current_be = 0.0

        hist = self._baseline_history.setdefault(caliber_ref, {})
        prev_epochs = [ep for ep in hist if ep < epoch]
        if prev_epochs:
            baseline_be = hist[max(prev_epochs)]
        else:
            baseline_be = current_be
        drift_delta = abs(current_be - baseline_be)
        drift_alert = drift_delta > self._config.drift_alert_threshold

        if healthy_values or not hist:
            hist[epoch] = current_be
        q_tuple = tuple(sorted(quarantined_ids))
        self._quarantined_history.setdefault(caliber_ref, {})[epoch] = q_tuple

        health_entries: list[ShardHealth] = []
        for bucket in shards:
            sid = bucket.shard_id
            is_q = sid in quarantined_ids
            health_entries.append(
                ShardHealth(
                    shard_id=sid,
                    count=len(bucket.candidates),
                    mean_beat_error_ms=round(shard_means.get(sid, 0.0), 6),
                    raw_score=round(raw_score_map.get(sid, 0.0), 6),
                    normalized_weight=normalized.get(sid, 0.0),
                    quarantined=is_q,
                    reason=reasons.get(sid, "healthy"),
                )
            )

        return DriftGateReport(
            caliber_ref=caliber_ref,
            epoch=epoch,
            policy_epoch=active_policy,
            baseline_beat_error_ms=round(baseline_be, 6),
            current_beat_error_ms=round(current_be, 6),
            drift_delta_ms=round(drift_delta, 6),
            drift_alert=drift_alert,
            quarantined_shards=q_tuple,
            shard_weights=normalized,
            shards=tuple(health_entries),
        )

    def fence_policy_epoch(
        self,
        caliber_ref: str,
        target_epoch: int,
        new_policy_epoch: int | None = None,
    ) -> int:
        """Reset drift baselines above target_epoch and advance policy fencing epoch."""
        hist = self._baseline_history.setdefault(caliber_ref, {})
        q_hist = self._quarantined_history.setdefault(caliber_ref, {})
        removed = 0
        for ep in [e for e in hist if e > target_epoch]:
            del hist[ep]
            removed += 1
        for ep in [e for e in q_hist if e > target_epoch]:
            del q_hist[ep]
        next_pol = (
            new_policy_epoch
            if new_policy_epoch is not None
            else self._policy_epochs.get(caliber_ref, 0) + 1
        )
        self._policy_epochs[caliber_ref] = next_pol
        return removed
