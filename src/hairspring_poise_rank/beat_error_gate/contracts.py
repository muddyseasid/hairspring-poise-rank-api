"""Contracts for beat-error drift gating and outlier shard quarantine."""

from __future__ import annotations

from dataclasses import dataclass, field


class PolicyEpochError(RuntimeError):
    """Raised when a beat-error gate check uses a stale policy epoch."""


@dataclass(frozen=True)
class BeatGateConfig:
    """Thresholds for beat-error drift detection and shard quarantine."""

    max_beat_error_ms: float = 0.85
    quarantine_sigma: float = 3.0
    drift_alert_threshold: float = 0.35
    temperature: float = 1.0

    def __post_init__(self) -> None:
        if self.max_beat_error_ms <= 0.0:
            raise ValueError("max_beat_error_ms must be positive")
        if self.quarantine_sigma <= 0.0:
            raise ValueError("quarantine_sigma must be positive")
        if self.temperature <= 0.0:
            raise ValueError("temperature must be positive")


@dataclass(frozen=True)
class ShardHealth:
    """Per-shard beat-error telemetry and quarantine decision."""

    shard_id: int
    count: int
    mean_beat_error_ms: float
    raw_score: float
    normalized_weight: float
    quarantined: bool
    reason: str = ""

    def to_dict(self) -> dict[str, object]:
        """Serialize shard health metrics."""
        return {
            "shard_id": self.shard_id,
            "count": self.count,
            "mean_beat_error_ms": self.mean_beat_error_ms,
            "raw_score": self.raw_score,
            "normalized_weight": self.normalized_weight,
            "quarantined": self.quarantined,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class DriftGateReport:
    """Aggregated beat-error gate decision for a caliber batch."""

    caliber_ref: str
    epoch: int
    policy_epoch: int
    baseline_beat_error_ms: float
    current_beat_error_ms: float
    drift_delta_ms: float
    drift_alert: bool
    quarantined_shards: tuple[int, ...] = field(default_factory=tuple)
    shard_weights: dict[int, float] = field(default_factory=dict)
    shards: tuple[ShardHealth, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, object]:
        """Serialize report into a JSON-compatible dictionary."""
        return {
            "caliber_ref": self.caliber_ref,
            "epoch": self.epoch,
            "policy_epoch": self.policy_epoch,
            "baseline_beat_error_ms": self.baseline_beat_error_ms,
            "current_beat_error_ms": self.current_beat_error_ms,
            "drift_delta_ms": self.drift_delta_ms,
            "drift_alert": self.drift_alert,
            "quarantined_shards": list(self.quarantined_shards),
            "shard_weights": {str(k): v for k, v in self.shard_weights.items()},
            "shards": [s.to_dict() for s in self.shards],
        }
