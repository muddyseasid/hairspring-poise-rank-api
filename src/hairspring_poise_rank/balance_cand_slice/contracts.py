"""Data contracts for balance-wheel poise candidate slicing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

CandidateKey = tuple[str, str, int]


@dataclass(frozen=True)
class SliceConfig:
    """Configuration rules for causal filtering and sharding."""

    shard_count: int = 4
    min_amplitude_deg: float = 180.0
    max_amplitude_deg: float = 330.0
    min_beat_freq_vph: float = 14400.0
    max_beat_freq_vph: float = 72000.0
    padding_sku_prefix: str = "PAD_"

    def __post_init__(self) -> None:
        if self.shard_count < 1:
            raise ValueError("shard_count must be >= 1")


@dataclass(frozen=True)
class BalanceCandidate:
    """Single bench measurement of a poise-screw and hairspring pairing."""

    caliber_ref: str
    poise_sku: str
    bench_seq: int
    bench_ts: float
    inertia_mg_mm2: float
    amplitude_deg: float
    rate_delta_s_day: float
    vertical_delta_s_day: float
    lift_angle_deg: float
    beat_freq_vph: float
    beat_error_ms: float = 0.10
    target_quality: float = 0.0
    is_padding: bool = False
    rejected: bool = False
    mask: int = 1
    bench_slot: str = "B0"

    def to_dict(self) -> dict[str, Any]:
        """Serialize candidate into a JSON-compatible dictionary."""
        return {
            "caliber_ref": self.caliber_ref,
            "poise_sku": self.poise_sku,
            "bench_seq": self.bench_seq,
            "bench_ts": self.bench_ts,
            "inertia_mg_mm2": self.inertia_mg_mm2,
            "amplitude_deg": self.amplitude_deg,
            "rate_delta_s_day": self.rate_delta_s_day,
            "vertical_delta_s_day": self.vertical_delta_s_day,
            "lift_angle_deg": self.lift_angle_deg,
            "beat_freq_vph": self.beat_freq_vph,
            "beat_error_ms": self.beat_error_ms,
            "target_quality": self.target_quality,
            "is_padding": self.is_padding,
            "rejected": self.rejected,
            "mask": self.mask,
            "bench_slot": self.bench_slot,
        }


@dataclass(frozen=True)
class FilteredStats:
    """Counters describing excluded rows during slicing."""

    total_received: int = 0
    accepted: int = 0
    dropped_future: int = 0
    dropped_padding: int = 0
    dropped_rejected: int = 0
    dropped_non_finite: int = 0
    dropped_duplicate: int = 0


@dataclass(frozen=True)
class ShardBucket:
    """Deterministic shard partition of accepted candidates."""

    shard_id: int
    candidates: tuple[BalanceCandidate, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class SliceOutcome:
    """Result of canonical filtering and optional sharding."""

    caliber_ref: str
    cutoff_ts: float | None
    candidates: tuple[BalanceCandidate, ...]
    shards: tuple[ShardBucket, ...]
    stats: FilteredStats
    payload_hash: str
