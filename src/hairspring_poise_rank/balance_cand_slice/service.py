"""Canonical intake, causal bench-log cutoff, masking, and sharding service."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Iterable, Mapping, Sequence

from hairspring_poise_rank.balance_cand_slice.contracts import (
    BalanceCandidate,
    CandidateKey,
    FilteredStats,
    ShardBucket,
    SliceConfig,
    SliceOutcome,
)


def canonical_key(candidate: BalanceCandidate) -> CandidateKey:
    """Return canonical ordering key (caliber_ref, poise_sku, bench_seq)."""
    return (candidate.caliber_ref, candidate.poise_sku, candidate.bench_seq)


def _format_num(value: float) -> str:
    """Format a finite float deterministically for payload hashing."""
    return repr(0.0 if value == 0.0 else float(value))


def compute_payload_hash(candidates: Sequence[BalanceCandidate]) -> str:
    """Compute an order-independent SHA-256 digest of accepted candidates."""
    ordered = sorted(candidates, key=canonical_key)
    rows = [
        [
            c.caliber_ref,
            c.poise_sku,
            c.bench_seq,
            _format_num(c.bench_ts),
            _format_num(c.inertia_mg_mm2),
            _format_num(c.amplitude_deg),
            _format_num(c.rate_delta_s_day),
            _format_num(c.vertical_delta_s_day),
            _format_num(c.lift_angle_deg),
            _format_num(c.beat_freq_vph),
            _format_num(c.beat_error_ms),
            _format_num(c.target_quality),
        ]
        for c in ordered
    ]
    encoded = json.dumps(rows, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class BalanceCandSliceService:
    """Filters, canonicalizes, shards, and micro-batches poise candidates."""

    def __init__(self, config: SliceConfig | None = None) -> None:
        self._config = config or SliceConfig()

    @property
    def config(self) -> SliceConfig:
        """Return active slicing configuration."""
        return self._config

    def parse_candidate(self, raw: BalanceCandidate | Mapping[str, object]) -> BalanceCandidate:
        """Normalize a raw mapping or BalanceCandidate instance."""
        if isinstance(raw, BalanceCandidate):
            return raw
        return BalanceCandidate(
            caliber_ref=str(raw.get("caliber_ref", "")),
            poise_sku=str(raw.get("poise_sku", "")),
            bench_seq=int(raw.get("bench_seq", 0)),
            bench_ts=float(raw.get("bench_ts", 0.0)),
            inertia_mg_mm2=float(raw.get("inertia_mg_mm2", 0.0)),
            amplitude_deg=float(raw.get("amplitude_deg", 0.0)),
            rate_delta_s_day=float(raw.get("rate_delta_s_day", 0.0)),
            vertical_delta_s_day=float(raw.get("vertical_delta_s_day", 0.0)),
            lift_angle_deg=float(raw.get("lift_angle_deg", 52.0)),
            beat_freq_vph=float(raw.get("beat_freq_vph", 28800.0)),
            beat_error_ms=float(raw.get("beat_error_ms", 0.1)),
            target_quality=float(raw.get("target_quality", 0.0)),
            is_padding=bool(raw.get("is_padding", False)),
            rejected=bool(raw.get("rejected", False)),
            mask=int(raw.get("mask", 1)),
            bench_slot=str(raw.get("bench_slot", "B0")),
        )

    def _is_padding_row(self, cand: BalanceCandidate) -> bool:
        if cand.is_padding or cand.mask == 0:
            return True
        if not cand.poise_sku or cand.poise_sku.startswith(self._config.padding_sku_prefix):
            return True
        return False

    def _is_numeric_valid(self, cand: BalanceCandidate) -> bool:
        numeric_fields = (
            cand.bench_ts,
            cand.inertia_mg_mm2,
            cand.amplitude_deg,
            cand.rate_delta_s_day,
            cand.vertical_delta_s_day,
            cand.lift_angle_deg,
            cand.beat_freq_vph,
            cand.beat_error_ms,
            cand.target_quality,
        )
        if not all(math.isfinite(val) for val in numeric_fields):
            return False
        if cand.inertia_mg_mm2 <= 0.0 or cand.lift_angle_deg <= 0.0:
            return False
        if not (self._config.min_beat_freq_vph <= cand.beat_freq_vph <= self._config.max_beat_freq_vph):
            return False
        if cand.beat_error_ms < 0.0:
            return False
        return True

    def assign_shard(self, candidate: BalanceCandidate, shard_count: int | None = None) -> int:
        """Assign deterministic shard ID from canonical (caliber_ref, poise_sku, bench_seq)."""
        count = shard_count if shard_count is not None else self._config.shard_count
        if count < 1:
            raise ValueError("shard_count must be >= 1")
        token = f"{candidate.caliber_ref}|{candidate.poise_sku}|{candidate.bench_seq}"
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "big") % count

    def slice_candidates(
        self,
        raw_candidates: Iterable[BalanceCandidate | Mapping[str, object]],
        caliber_ref: str | None = None,
        cutoff_ts: float | None = None,
        shard_count: int | None = None,
    ) -> SliceOutcome:
        """Filter invalid/padding/future records, deduplicate, sort, and shard."""
        total = 0
        dropped_future = 0
        dropped_padding = 0
        dropped_rejected = 0
        dropped_non_finite = 0
        dropped_duplicate = 0
        seen: dict[CandidateKey, BalanceCandidate] = {}
        inferred_caliber = caliber_ref or ""

        for raw in raw_candidates:
            total += 1
            cand = self.parse_candidate(raw)
            if not inferred_caliber and cand.caliber_ref and not self._is_padding_row(cand):
                inferred_caliber = cand.caliber_ref
            if caliber_ref and cand.caliber_ref != caliber_ref:
                if self._is_padding_row(cand):
                    dropped_padding += 1
                else:
                    dropped_rejected += 1
                continue
            if self._is_padding_row(cand):
                dropped_padding += 1
                continue
            if cand.rejected:
                dropped_rejected += 1
                continue
            if not self._is_numeric_valid(cand):
                dropped_non_finite += 1
                continue
            if cutoff_ts is not None and cand.bench_ts > cutoff_ts:
                dropped_future += 1
                continue
            key = canonical_key(cand)
            if key in seen:
                dropped_duplicate += 1
                continue
            seen[key] = cand

        ordered = tuple(seen[k] for k in sorted(seen.keys()))
        buckets = self.partition_shards(ordered, shard_count=shard_count)
        stats = FilteredStats(
            total_received=total,
            accepted=len(ordered),
            dropped_future=dropped_future,
            dropped_padding=dropped_padding,
            dropped_rejected=dropped_rejected,
            dropped_non_finite=dropped_non_finite,
            dropped_duplicate=dropped_duplicate,
        )
        return SliceOutcome(
            caliber_ref=inferred_caliber or (caliber_ref or "UNKNOWN"),
            cutoff_ts=cutoff_ts,
            candidates=ordered,
            shards=buckets,
            stats=stats,
            payload_hash=compute_payload_hash(ordered),
        )

    def partition_shards(
        self,
        candidates: Sequence[BalanceCandidate],
        shard_count: int | None = None,
    ) -> tuple[ShardBucket, ...]:
        """Partition canonical candidates across deterministic hash shards."""
        count = shard_count if shard_count is not None else self._config.shard_count
        grouped: dict[int, list[BalanceCandidate]] = {idx: [] for idx in range(count)}
        for cand in sorted(candidates, key=canonical_key):
            sid = self.assign_shard(cand, shard_count=count)
            grouped[sid].append(cand)
        return tuple(
            ShardBucket(shard_id=sid, candidates=tuple(grouped[sid]))
            for sid in range(count)
        )

    def split_micro_batches(
        self,
        candidates: Sequence[BalanceCandidate],
        batch_size: int,
    ) -> list[tuple[BalanceCandidate, ...]]:
        """Split candidates into deterministic micro-batches of size batch_size."""
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        ordered = list(candidates)
        return [
            tuple(ordered[idx : idx + batch_size])
            for idx in range(0, len(ordered), batch_size)
        ]
