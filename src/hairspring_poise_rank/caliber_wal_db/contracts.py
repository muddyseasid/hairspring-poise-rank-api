"""Contracts and exceptions for the SQLite WAL caliber ledger."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


class BatchConflictError(RuntimeError):
    """Raised when a batch_key is reused with a conflicting payload_hash."""


class EpochConflictError(RuntimeError):
    """Raised when an optimistic expected_epoch does not match current_epoch."""


@dataclass(frozen=True)
class CaliberEpochState:
    """Active epoch and policy epoch tracked in caliber_epochs."""

    caliber_ref: str
    current_epoch: int
    policy_epoch: int
    updated_at: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CommitRequest:
    """Payload describing a poise-ranking commit attempt."""

    caliber_ref: str
    batch_key: str
    expected_epoch: int
    payload_hash: str
    digest: str
    top_k: list[dict[str, Any]]
    weights: dict[str, float]


@dataclass(frozen=True)
class CommitRecord:
    """Persisted commit row from poise_rank_commits."""

    commit_id: int
    caliber_ref: str
    batch_key: str
    epoch: int
    payload_hash: str
    digest: str
    top_k: list[dict[str, Any]]
    weights: dict[str, float]
    status: str
    created_at: float
    idempotent_replay: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RetractedWeightRecord:
    """Persisted late poise-screw retraction row from retracted_weights."""

    retraction_id: int
    caliber_ref: str
    batch_key: str
    poise_sku: str
    bench_seq: int
    epoch: int
    reason: str
    created_at: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RollbackReceipt:
    """Summary returned when rolling back a caliber to an earlier epoch."""

    caliber_ref: str
    previous_epoch: int
    target_epoch: int
    new_policy_epoch: int
    rolled_back_commits: int


@dataclass(frozen=True)
class LedgerSnapshot:
    """Complete ledger state for a single caliber."""

    epoch_state: CaliberEpochState
    commits: tuple[CommitRecord, ...] = field(default_factory=tuple)
    retractions: tuple[RetractedWeightRecord, ...] = field(default_factory=tuple)
