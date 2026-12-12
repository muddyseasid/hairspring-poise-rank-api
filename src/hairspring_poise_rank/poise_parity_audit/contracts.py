"""Contracts for six-mode parity auditing, fault replay, and benchmarking."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

EXECUTION_MODES: tuple[str, ...] = (
    "single",
    "micro",
    "full",
    "shuffled",
    "sharded",
    "padded",
)


@dataclass(frozen=True)
class ModeExecutionSnapshot:
    """Deterministic output fingerprint captured for one execution layout."""

    mode: str
    accepted_count: int
    digest: str
    score_sum_str: str
    top_k_skus: tuple[str, ...]
    top_k_scores: tuple[str, ...]
    weights_str: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["top_k_skus"] = list(self.top_k_skus)
        data["top_k_scores"] = list(self.top_k_scores)
        return data


@dataclass(frozen=True)
class ParityAuditReport:
    """Comparison summary across single, micro, full, shuffled, sharded, and padded."""

    caliber_ref: str
    all_modes_equal: bool
    baseline_mode: str
    mismatches: tuple[str, ...] = field(default_factory=tuple)
    snapshots: tuple[ModeExecutionSnapshot, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "caliber_ref": self.caliber_ref,
            "all_modes_equal": self.all_modes_equal,
            "baseline_mode": self.baseline_mode,
            "mismatches": list(self.mismatches),
            "snapshots": [s.to_dict() for s in self.snapshots],
        }


@dataclass(frozen=True)
class FaultReplayReport:
    """End-to-end verification of parity, retraction exactness, and rollback fencing."""

    passed: bool
    six_mode_parity: bool
    retraction_exact_match: bool
    rollback_fencing_verified: bool
    stale_epoch_rejected: bool
    quarantine_verified: bool
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BenchmarkReport:
    """Throughput, latency, and tracemalloc peak memory metrics."""

    items: int
    batches: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_batch_ms: float
    peak_memory_kib: float
    memory_per_item_bytes: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ReadonlyRecomputeReport:
    """Read-only recompute verdict: live-weight ranking plus batched-vs-full parity.

    The recompute runs on throwaway services, so the authoritative ledger and the
    in-use ranking weights are never mutated. ``batched_matches_full`` certifies
    that streaming the candidates in chunks yields the exact same Top-K, digest,
    and updated weights as a single full-batch pass under the same live weights.
    """

    caliber_ref: str
    accepted_count: int
    read_only: bool
    baseline_weights: dict[str, float]
    full_top_k_skus: tuple[str, ...]
    full_digest: str
    full_score_sum_str: str
    full_updated_weights: dict[str, float]
    batched_top_k_skus: tuple[str, ...]
    batched_digest: str
    batched_updated_weights: dict[str, float]
    batched_matches_full: bool
    peak_memory_kib: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "caliber_ref": self.caliber_ref,
            "accepted_count": self.accepted_count,
            "read_only": self.read_only,
            "baseline_weights": dict(self.baseline_weights),
            "full_top_k_skus": list(self.full_top_k_skus),
            "full_digest": self.full_digest,
            "full_score_sum_str": self.full_score_sum_str,
            "full_updated_weights": dict(self.full_updated_weights),
            "batched_top_k_skus": list(self.batched_top_k_skus),
            "batched_digest": self.batched_digest,
            "batched_updated_weights": dict(self.batched_updated_weights),
            "batched_matches_full": self.batched_matches_full,
            "peak_memory_kib": self.peak_memory_kib,
        }


@dataclass(frozen=True)
class AssemblyReleaseVerdict:
    """Deterministic ruling on whether a historical commit receipt may release work.

    A receipt stays valid for read-only traceability (ledger lookup, audit,
    retraction bookkeeping) but may only gate assembly release while it remains
    the committed, non-rolled-back head of the caliber and its stored weights
    still equal the in-use weights. Any epoch or weight advancement fences it.
    """

    caliber_ref: str
    batch_key: str
    commit_found: bool
    commit_status: str
    commit_epoch: int | None
    current_epoch: int
    policy_epoch: int
    weights_match: bool
    release_allowed: bool
    allowed_uses: tuple[str, ...]
    denied_reason: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "caliber_ref": self.caliber_ref,
            "batch_key": self.batch_key,
            "commit_found": self.commit_found,
            "commit_status": self.commit_status,
            "commit_epoch": self.commit_epoch,
            "current_epoch": self.current_epoch,
            "policy_epoch": self.policy_epoch,
            "weights_match": self.weights_match,
            "release_allowed": self.release_allowed,
            "allowed_uses": list(self.allowed_uses),
            "denied_reason": self.denied_reason,
        }
