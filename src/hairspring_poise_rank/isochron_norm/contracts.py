"""Contracts for median-of-three anchored isochronism standardization."""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction

from hairspring_poise_rank.balance_cand_slice.contracts import BalanceCandidate

FEATURE_NAMES: tuple[str, ...] = (
    "inertia_z",
    "amplitude_z",
    "rate_delta_z",
    "vertical_delta_z",
    "lift_angle_z",
)


@dataclass(frozen=True)
class NormConfig:
    """Standardization parameters and Phase-2 thermal hook metadata."""

    variance_floor: float = 1e-12
    quantize_decimals: int = 12
    thermal_band_c: float | None = None

    def __post_init__(self) -> None:
        if self.variance_floor < 0.0:
            raise ValueError("variance_floor must be non-negative")
        if not (4 <= self.quantize_decimals <= 18):
            raise ValueError("quantize_decimals must be between 4 and 18")


@dataclass(frozen=True)
class FeatureMoments:
    """Shift-anchored exact moments for a single balance feature."""

    feature_name: str
    count: int
    anchor: Fraction
    mean_shifted: Fraction
    variance: Fraction
    std_dev: Fraction
    zero_variance: bool

    def to_summary(self) -> dict[str, object]:
        """Serialize moments to JSON-friendly numeric fields."""
        return {
            "feature_name": self.feature_name,
            "count": self.count,
            "anchor": float(self.anchor),
            "mean": float(self.anchor + self.mean_shifted),
            "variance": float(self.variance),
            "std_dev": float(self.std_dev),
            "zero_variance": self.zero_variance,
        }


@dataclass(frozen=True)
class StandardizedCandidate:
    """Balance candidate paired with exact rational standardized features."""

    candidate: BalanceCandidate
    z_features: dict[str, Fraction]
    epoch: int = 0


@dataclass(frozen=True)
class NormalizationResult:
    """Standardized batch output with per-feature moment diagnostics."""

    caliber_ref: str
    epoch: int
    is_empty: bool
    records: tuple[StandardizedCandidate, ...] = field(default_factory=tuple)
    moments: dict[str, FeatureMoments] = field(default_factory=dict)
