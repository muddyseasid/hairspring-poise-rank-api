"""Contracts for exact rational score reduction and Top-K poise ranking."""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from hairspring_poise_rank.balance_cand_slice.contracts import CandidateKey

DEFAULT_WEIGHTS: dict[str, float] = {
    "inertia_z": -0.25,
    "amplitude_z": 0.40,
    "rate_delta_z": -0.65,
    "vertical_delta_z": -0.50,
    "lift_angle_z": 0.15,
}


@dataclass(frozen=True)
class ScoringConfig:
    """Configuration for rational scoring and Top-K readout."""

    top_k: int = 5
    quantize_decimals: int = 12
    feature_weights: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_WEIGHTS)
    )

    def __post_init__(self) -> None:
        if self.top_k < 1:
            raise ValueError("top_k must be >= 1")
        if not (4 <= self.quantize_decimals <= 18):
            raise ValueError("quantize_decimals must be between 4 and 18")


@dataclass(frozen=True)
class RankedPoiseScrew:
    """Single Top-K poise-screw recommendation with quantized readout score."""

    rank: int
    caliber_ref: str
    poise_sku: str
    bench_seq: int
    score_str: str
    score_float: float
    beat_error_ms: float

    def to_dict(self) -> dict[str, Any]:
        """Convert ranked recommendation to JSON-friendly dictionary."""
        return {
            "rank": self.rank,
            "caliber_ref": self.caliber_ref,
            "poise_sku": self.poise_sku,
            "bench_seq": self.bench_seq,
            "score_str": self.score_str,
            "score_float": self.score_float,
            "beat_error_ms": self.beat_error_ms,
        }


@dataclass
class RationalAccumulator:
    """Associative, commutative exact rational accumulator for a caliber."""

    caliber_ref: str
    count: int = 0
    score_sum: Fraction = field(default_factory=lambda: Fraction(0, 1))
    feature_sums: dict[str, Fraction] = field(default_factory=dict)
    item_scores: dict[CandidateKey, Fraction] = field(default_factory=dict)
    item_beat_errors: dict[CandidateKey, float] = field(default_factory=dict)
    item_epochs: dict[CandidateKey, int] = field(default_factory=dict)


@dataclass(frozen=True)
class ReductionReport:
    """Readout report containing quantized aggregates and Top-K ranking."""

    caliber_ref: str
    active_count: int
    score_sum_str: str
    mean_score_str: str
    digest: str
    top_k: tuple[RankedPoiseScrew, ...]
    feature_sums_str: dict[str, str]


@dataclass(frozen=True)
class RetractionReceipt:
    """Audit record returned after retracting a poise-screw contribution."""

    caliber_ref: str
    key: CandidateKey
    retracted: bool
    remaining_count: int
    updated_digest: str
